"""
Source and receiver geometry for surfaces at rest and in a rotating frame.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np

from .data import AcousticParameters, PropagationBounds, ReceiverSet, RotatingFrameConfig, SourceGeometry


Array = np.ndarray
_EPS: Final[float] = 1.0e-300


@dataclass(frozen=True)
class GeometryBatch:
    """
    Holds the source and receiver geometry for one batch of receivers.
    """

    observer_points: Array
    source_points: Array
    source_normals: Array
    source_area: Array
    r_vec: Array
    r_mag: Array
    r_hat: Array
    cos_theta: Array
    time: float | None = None


@dataclass(frozen=True)
class RotatingSourceKinematics:
    omega_vector: Array
    velocity: Array
    acceleration: Array
    mach: Array
    mach_dot: Array
    normal_mach: Array


@dataclass
class StationaryGeometryModel:
    """
    A class to compute the source and receiver geometry for a source surface at rest.

    Parameters
    ----------
    acoustic_parameters : AcousticParameters
        Acoustic parameters, of which only the sound speed is used here.
    """

    acoustic_parameters: AcousticParameters

    def compute_local_bounds(self, source_geometry: SourceGeometry, receivers: ReceiverSet):
        """
        Computes the minimum and maximum propagation delay from the local source points to each receiver.

        Returns
        -------
        PropagationBounds
            Delays of each receiver and their overall minimum and maximum.
        """

        source = _as_points(source_geometry.points, "source_geometry.points")
        observers = _as_points(receivers.points, "receivers.points")
        c = _positive_sound_speed(self.acoustic_parameters.sound_speed)

        receiver_min = np.full(observers.shape[0], np.inf, dtype=float)
        receiver_max = np.zeros(observers.shape[0], dtype=float)

        for i, observer_point in enumerate(observers):
            r_mag = np.linalg.norm(source - observer_point[None, :], axis=1)
            if r_mag.size == 0:
                continue
            receiver_min[i] = float(np.min(r_mag) / c)
            receiver_max[i] = float(np.max(r_mag) / c)

        return _finalize_receiver_bounds(receiver_min, receiver_max)

    def compute_batch_geometry(
        self,
        source_geometry: SourceGeometry,
        observer_points: Array,
        time: float | None = None,
    ):
        source = _as_points(source_geometry.points, "source_geometry.points")
        normals = _as_points(source_geometry.normals, "source_geometry.normals")
        area = _as_vector(source_geometry.area, "source_geometry.area")
        observers = _as_points(observer_points, "observer_points")
        _validate_source_geometry(source, normals, area)

        return _build_geometry_batch(
            source_points=source,
            source_normals=normals,
            source_area=area,
            observer_points=observers,
            time=time,
        )

    def compute_geometry_at_time(
        self,
        source_geometry: SourceGeometry,
        observer_points: Array,
        time: float,
    ):
        """
        Builds the source and receiver geometry for a batch of receivers.

        Parameters
        ----------
        source_geometry : SourceGeometry
            Points, normals and area of the local source.
        observer_points : ndarray
            Receiver positions, shape (n_observers, 3).
        time : float
            Source time, not used for a surface at rest.

        Returns
        -------
        GeometryBatch
            Distances and directions for each pair of receiver and source point.
        """

        return self.compute_batch_geometry(source_geometry, observer_points, time=time)


@dataclass
class RotatingReferenceFrameGeometryModel:
    """
    A class to compute the source and receiver geometry in a frame that rotates with the source surface.

    Parameters
    ----------
    acoustic_parameters : AcousticParameters
        Holds the sound speed.
    rotating_frame : RotatingFrameConfig
        Angular velocity omega, rotation axis and rotation center.
    """

    acoustic_parameters: AcousticParameters
    rotating_frame: RotatingFrameConfig

    def __post_init__(self):
        self._axis = _unit_vector(np.asarray(self.rotating_frame.rotation_axis, dtype=float), "rotation_axis")
        self._center = np.asarray(self.rotating_frame.rotation_center, dtype=float)
        if self._center.shape != (3,):
            raise ValueError("rotating_frame.rotation_center must have length 3.")
        self._omega_vector = float(self.rotating_frame.omega) * self._axis

    @property
    def axis(self):
        """
        Unit vector along the rotation axis.
        """

        return self._axis

    @property
    def center(self):
        """
        Center of the rotation.
        """

        return self._center

    @property
    def omega_vector(self):
        """
        Angular velocity omega times the unit vector of the axis.
        """

        return self._omega_vector

    def compute_local_bounds(self, source_geometry: SourceGeometry, receivers: ReceiverSet):
        """
        Computes propagation delay bounds that hold for any rotation angle.
        Without rotation the stationary bounds are used.
        """

        source = _as_points(source_geometry.points, "source_geometry.points")
        observers = _as_points(receivers.points, "receivers.points")
        c = _positive_sound_speed(self.acoustic_parameters.sound_speed)

        receiver_min = np.full(observers.shape[0], np.inf, dtype=float)
        receiver_max = np.zeros(observers.shape[0], dtype=float)

        if np.linalg.norm(self.omega_vector) <= 0.0:
            for i, observer_point in enumerate(observers):
                r_mag = np.linalg.norm(source - observer_point[None, :], axis=1)
                if r_mag.size == 0:
                    continue
                receiver_min[i] = float(np.min(r_mag) / c)
                receiver_max[i] = float(np.max(r_mag) / c)
            return _finalize_receiver_bounds(receiver_min, receiver_max)

        # Axial and radial position of each source point
        xi_s = source - self.center[None, :]
        z_s = xi_s @ self.axis
        rho_s = np.linalg.norm(xi_s - z_s[:, None] * self.axis[None, :], axis=1)

        for i, observer_point in enumerate(observers):
            xi_o = observer_point - self.center
            z_o = float(xi_o @ self.axis)
            rho_o = float(np.linalg.norm(xi_o - z_o * self.axis))

            dz = z_s - z_o
            r_min = np.sqrt(dz * dz + (rho_s - rho_o) ** 2)
            r_max = np.sqrt(dz * dz + (rho_s + rho_o) ** 2)

            if r_min.size == 0:
                continue
            receiver_min[i] = float(np.min(r_min) / c)
            receiver_max[i] = float(np.max(r_max) / c)

        return _finalize_receiver_bounds(receiver_min, receiver_max)

    def rotate_observers_to_body_frame(self, observer_points: Array, time: float):
        """
        Rotates the receiver positions about the axis into the body frame at a given time.
        """

        observers = _as_points(observer_points, "observer_points")
        theta = -float(self.rotating_frame.omega) * float(time)
        rotation = rotation_matrix(self.axis, theta)
        shifted = observers - self.center[None, :]
        return self.center[None, :] + shifted @ rotation.T

    def compute_source_kinematics(self, source_geometry: SourceGeometry):
        source = _as_points(source_geometry.points, "source_geometry.points")
        normals = _as_points(source_geometry.normals, "source_geometry.normals")
        _validate_source_geometry(source, normals, _as_vector(source_geometry.area, "source_geometry.area"))

        rel = source - self.center[None, :]
        omega_vec = self.omega_vector
        velocity = np.cross(omega_vec[None, :], rel)
        acceleration = np.cross(omega_vec[None, :], velocity)

        c = _positive_sound_speed(self.acoustic_parameters.sound_speed)
        mach = velocity / c
        mach_dot = acceleration / c
        normal_mach = np.einsum("ij,ij->i", mach, normals)

        return RotatingSourceKinematics(
            omega_vector=omega_vec.copy(),
            velocity=velocity,
            acceleration=acceleration,
            mach=mach,
            mach_dot=mach_dot,
            normal_mach=normal_mach,
        )

    def compute_batch_geometry(
        self,
        source_geometry: SourceGeometry,
        observer_points: Array,
        time: float,
    ):
        source = _as_points(source_geometry.points, "source_geometry.points")
        normals = _as_points(source_geometry.normals, "source_geometry.normals")
        area = _as_vector(source_geometry.area, "source_geometry.area")
        _validate_source_geometry(source, normals, area)

        observers_body = self.rotate_observers_to_body_frame(observer_points, time=time)
        return _build_geometry_batch(
            source_points=source,
            source_normals=normals,
            source_area=area,
            observer_points=observers_body,
            time=float(time),
        )

    def compute_geometry_at_time(
        self,
        source_geometry: SourceGeometry,
        observer_points: Array,
        time: float,
    ):
        """
        Builds the source and receiver geometry in the body frame at one source time.
        """

        return self.compute_batch_geometry(source_geometry, observer_points, time=time)




def _build_geometry_batch(
    source_points: Array,
    source_normals: Array,
    source_area: Array,
    observer_points: Array,
    time: float | None,
):
    r_vec = observer_points[:, None, :] - source_points[None, :, :]
    r_mag = np.linalg.norm(r_vec, axis=2)
    safe_r = np.maximum(r_mag, _EPS)
    r_hat = r_vec / safe_r[:, :, None]
    cos_theta = np.einsum("osj,sj->os", r_hat, source_normals)

    return GeometryBatch(
        observer_points=observer_points,
        source_points=source_points,
        source_normals=source_normals,
        source_area=source_area,
        r_vec=r_vec,
        r_mag=r_mag,
        r_hat=r_hat,
        cos_theta=cos_theta,
        time=time,
    )


def rotation_matrix(axis: Array, angle: float):
    """
    Returns the matrix of a rotation by angle about axis, from Rodrigues' formula.

    Parameters
    ----------
    axis : array_like
        Rotation axis, normalized here.
    angle : float
        Rotation angle.

    Returns
    -------
    ndarray
        Rotation matrix, shape (3, 3).
    """

    k = _unit_vector(np.asarray(axis, dtype=float), "axis")
    kx, ky, kz = k
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    v = 1.0 - c

    return np.array(
        [
            [kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s],
            [ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s],
            [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
        ],
        dtype=float,
    )


def _as_points(array: Array, name: str):
    arr = np.asarray(array, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3), got {arr.shape}.")
    return arr


def _as_vector(array: Array, name: str):
    arr = np.asarray(array, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got {arr.shape}.")
    return arr


def _validate_source_geometry(points: Array, normals: Array, area: Array):
    if normals.shape != points.shape:
        raise ValueError("source normals must have the same shape as source points.")
    if area.shape[0] != points.shape[0]:
        raise ValueError("source area must have length n_source.")


def _unit_vector(vector: Array, name: str):
    arr = np.asarray(vector, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have length 3.")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError(f"{name} must be non-zero.")
    return arr / norm


def _positive_sound_speed(sound_speed: float):
    c = float(sound_speed)
    if c <= 0.0:
        raise ValueError("acoustic_parameters.sound_speed must be positive.")
    return c


def _finalize_receiver_bounds(receiver_min: Array, receiver_max: Array):
    receiver_min = np.asarray(receiver_min, dtype=float)
    receiver_max = np.asarray(receiver_max, dtype=float)
    finite = np.isfinite(receiver_min)
    if not np.any(finite):
        return PropagationBounds(
            t_min_delay=float("inf"),
            t_max_delay=0.0,
            receiver_min_delay=receiver_min,
            receiver_max_delay=receiver_max,
        )
    if np.any(receiver_max[finite] < receiver_min[finite]):
        raise ValueError("Invalid propagation bounds: max delay is smaller than min delay.")
    return PropagationBounds(
        t_min_delay=float(np.min(receiver_min[finite])),
        t_max_delay=float(np.max(receiver_max[finite])),
        receiver_min_delay=receiver_min,
        receiver_max_delay=receiver_max,
    )


def _finalize_bounds(local_min: float, local_max: float):
    if not np.isfinite(local_min):
        return PropagationBounds(t_min_delay=float("inf"), t_max_delay=0.0)
    if local_max < local_min:
        raise ValueError("Invalid propagation bounds: max delay is smaller than min delay.")
    return PropagationBounds(t_min_delay=float(local_min), t_max_delay=float(local_max))
