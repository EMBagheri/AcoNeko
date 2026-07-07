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

    Parameters
    ----------
    source_points, source_normals : ndarray
        Positions and normals of the source points, shape (n_source, 3).
    source_area : ndarray
        Area of each source point, shape (n_source,).
    r_mag : ndarray
        Distance from each source point to each receiver, shape (n_observers, n_source).
    r_hat : ndarray
        Unit vector from each source point to each receiver, shape (n_observers, n_source, 3).
    """

    source_points: Array
    source_normals: Array
    source_area: Array
    r_mag: Array
    r_hat: Array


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

    def propagation_cache_key(self):
        return (float(self.acoustic_parameters.sound_speed),)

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

        receiver_min, receiver_max = _chunked_delay_bounds(
            source=source,
            observers=observers,
            sound_speed=c,
        )
        return _finalize_receiver_bounds(receiver_min, receiver_max)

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
        )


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

    def propagation_cache_key(self):
        return (float(self.acoustic_parameters.sound_speed),)

    def compute_local_bounds(self, source_geometry: SourceGeometry, receivers: ReceiverSet):
        """
        Computes propagation delay bounds that hold for any rotation angle.
        Without rotation the stationary bounds are used.
        """

        source = _as_points(source_geometry.points, "source_geometry.points")
        observers = _as_points(receivers.points, "receivers.points")
        c = _positive_sound_speed(self.acoustic_parameters.sound_speed)

        if np.linalg.norm(self.omega_vector) <= 0.0:
            receiver_min, receiver_max = _chunked_delay_bounds(
                source=source,
                observers=observers,
                sound_speed=c,
            )
            return _finalize_receiver_bounds(receiver_min, receiver_max)

        n_observers = int(observers.shape[0])
        receiver_min = np.full(n_observers, np.inf, dtype=float)
        receiver_max = np.zeros(n_observers, dtype=float)
        if source.shape[0] == 0:
            return _finalize_receiver_bounds(receiver_min, receiver_max)

        # Axial and radial position of each source point
        xi_s = source - self.center[None, :]
        z_s = xi_s @ self.axis
        rho_s = np.linalg.norm(xi_s - z_s[:, None] * self.axis[None, :], axis=1)

        # Axial and radial position of each receiver
        xi_o = observers - self.center[None, :]
        z_o = xi_o @ self.axis
        rho_o = np.linalg.norm(xi_o - z_o[:, None] * self.axis[None, :], axis=1)

        for start, stop in _observer_chunks(n_observers, source.shape[0]):
            dz = z_s[None, :] - z_o[start:stop, None]
            drho = rho_s[None, :] - rho_o[start:stop, None]
            srho = rho_s[None, :] + rho_o[start:stop, None]
            # Closest and farthest distance over one revolution
            r_min = np.sqrt(dz * dz + drho * drho)
            r_max = np.sqrt(dz * dz + srho * srho)

            receiver_min[start:stop] = np.min(r_min, axis=1) / c
            receiver_max[start:stop] = np.max(r_max, axis=1) / c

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

    def compute_geometry_at_time(
        self,
        source_geometry: SourceGeometry,
        observer_points: Array,
        time: float,
    ):
        """
        Builds the source and receiver geometry in the body frame at one source time.
        """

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
        )




def _build_geometry_batch(
    source_points: Array,
    source_normals: Array,
    source_area: Array,
    observer_points: Array,
):
    r_vec = observer_points[:, None, :] - source_points[None, :, :]
    r_mag = np.linalg.norm(r_vec, axis=-1)
    r_hat = r_vec / np.maximum(r_mag, _EPS)[..., None]

    return GeometryBatch(
        source_points=source_points,
        source_normals=source_normals,
        source_area=source_area,
        r_mag=r_mag,
        r_hat=r_hat,
    )



_BOUNDS_CHUNK_ELEMENTS: Final[int] = 4_194_304  # Array elements per chunk


def _observer_chunks(n_observers: int, n_source: int):
    """
    Yields (start, stop) ranges of receivers that limit the size of temporary arrays.
    """

    chunk = max(1, _BOUNDS_CHUNK_ELEMENTS // max(1, int(n_source)))
    for start in range(0, int(n_observers), chunk):
        yield start, min(start + chunk, int(n_observers))


def _chunked_delay_bounds(
    *,
    source: Array,
    observers: Array,
    sound_speed: float,
):
    """
    Computes the minimum and maximum propagation delay of each receiver over the local source points.
    """

    n_observers = int(observers.shape[0])
    receiver_min = np.full(n_observers, np.inf, dtype=float)
    receiver_max = np.zeros(n_observers, dtype=float)
    if source.shape[0] == 0:
        return receiver_min, receiver_max

    for start, stop in _observer_chunks(n_observers, source.shape[0]):
        r_vec = observers[start:stop, None, :] - source[None, :, :]
        delay = np.linalg.norm(r_vec, axis=-1) / sound_speed
        receiver_min[start:stop] = np.min(delay, axis=1)
        receiver_max[start:stop] = np.max(delay, axis=1)

    return receiver_min, receiver_max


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
