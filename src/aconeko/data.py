"""
Configuration dataclasses and the arrays of SourceGeometry, SourceStep, ReceiverSet and AcousticBlock.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


Array = np.ndarray


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _surface_vector3(value: Any, name: str) -> tuple[float, float, float]:
    if value is None:
        raise ValueError(f"{name} must contain exactly three finite values")
    try:
        vector = tuple(float(component) for component in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain exactly three finite values") from exc
    if len(vector) != 3 or not all(np.isfinite(component) for component in vector):
        raise ValueError(f"{name} must contain exactly three finite values")
    return vector


@dataclass(frozen=True)
class AcousticParameters:

    sound_speed: float
    length_scale: float = 1.0
    velocity_scale: float = 1.0
    density_scale: float = 1.0
    density: float = 1.0


@dataclass(frozen=True)
class Hdf5FilterConfig:
    """
    Low-pass Butterworth filter of p and p_dot from the HDF5 file.
    """

    enabled: bool = False
    cutoff_frequency: float | None = None
    order: int = 5


@dataclass(frozen=True)
class Hdf5TimeInterpolationConfig:

    enabled: bool = False


@dataclass(frozen=True)
class Hdf5SourceConfig:

    source_file: Path
    start_step: int = 1
    end_step: int | None = None
    stride: int = 1
    filter: Hdf5FilterConfig = Hdf5FilterConfig()
    time_interpolation: Hdf5TimeInterpolationConfig = Hdf5TimeInterpolationConfig()


@dataclass(frozen=True)
class Adios2SourceConfig:

    io_name: str = "curle_insitu_io"
    stream_name: str = "CurleStream"
    data_transport: str | None = None
    open_timeout_secs: float = 5.0


@dataclass(frozen=True)
class SourceConfig:

    mode: str
    hdf5: Hdf5SourceConfig | None = None
    adios2: Adios2SourceConfig | None = None


@dataclass(frozen=True)
class SourceRegionConfig:
    """
    Box between min_corner and max_corner that keeps the source points inside it.
    """

    min_corner: tuple[float, float, float] = (-np.inf, -np.inf, -np.inf)
    max_corner: tuple[float, float, float] = (np.inf, np.inf, np.inf)


@dataclass(frozen=True)
class AcousticAnalogyConfig:

    model: str = "curle"  # curle, fwh or fwh_permeable


@dataclass(frozen=True)
class RotatingFrameConfig:

    omega: float = 0.0
    rotation_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    rotation_center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    thickness_noise: bool = False


@dataclass(frozen=True)
class StreamingConfig:

    timestep_batch_size: int = 2
    observer_batch_size: int | None = None


@dataclass(frozen=True)
class ParallelConfig:

    decomposition: str = "source"
    parallel_io: bool = False


@dataclass(frozen=True)
class PointReceiverConfig:

    receiver_coords: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class ExistingMeshReceiverConfig:

    existing_mesh: Path


@dataclass(frozen=True)
class CornersReceiverConfig:

    corner_1: tuple[float, float, float]
    corner_2: tuple[float, float, float]
    n_1: int
    n_2: int


@dataclass(frozen=True)
class DirectivityReceiverConfig:
    """
    Directivity receivers on an arc, a circle or a hemisphere around center_m at radius_m.
    bands and reference_pressure_pa set the levels of the polar table.
    """

    kind: str
    center_m: tuple[float, float, float]
    radius_m: float
    samples: tuple[int, ...]
    plane_normal: tuple[float, float, float] | None = None
    polar_axis: tuple[float, float, float] | None = None
    reference_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    angular_span_deg: tuple[float, float] | None = None
    bands: str = "third_octave"
    reference_pressure_pa: float = 2.0e-5


@dataclass(frozen=True)
class ReceiverConfig:

    type: str
    method: str | None = None
    point: PointReceiverConfig | None = None
    from_existing_mesh: ExistingMeshReceiverConfig | None = None
    from_corners: CornersReceiverConfig | None = None
    directivity: DirectivityReceiverConfig | None = None


@dataclass(frozen=True)
class OutputUpdateConfig:

    enabled: bool = True
    flush_interval_steps: int = 1
    xdmf_update_interval_steps: int | None = None
    reduction_block_size: int = 1  # Output timesteps per reduction
    atomic_npz: bool = True


@dataclass(frozen=True)
class OutputConfig:

    output_file: Path
    write_xdmf: bool = True
    hdf5_dtype: str = "float32"  # or float64
    update: OutputUpdateConfig = OutputUpdateConfig()


@dataclass(frozen=True)
class DisplayConfig:

    show_progress: bool = True
    refresh_interval: float = 1.0
    print_rank: int = 0


@dataclass(frozen=True)
class ProfilingConfig:

    enabled: bool = False


@dataclass(frozen=True)
class AconekoConfig:

    source: SourceConfig
    source_region: SourceRegionConfig
    acoustic_parameters: AcousticParameters
    acoustic_analogy: AcousticAnalogyConfig
    rotating_frame: RotatingFrameConfig
    streaming: StreamingConfig
    parallel: ParallelConfig
    receiver: ReceiverConfig
    output: OutputConfig
    display: DisplayConfig
    profiling: ProfilingConfig = ProfilingConfig()
    config_file: Path | None = None

    @property
    def output_format(self) -> str:
        """
        Format of the output file, hdf5 for a mic_array and npz for point and directivity receivers.
        """

        return "hdf5" if self.receiver.type == "mic_array" else "npz"


@dataclass(frozen=True)
class SourceLayout:
    """
    Number of source points and the slice of them on this rank.
    """

    global_size: int
    local_start: int
    local_count: int

    @property
    def local_stop(self):
        return self.local_start + self.local_count

    @property
    def local_slice(self):
        return slice(self.local_start, self.local_stop)


@dataclass(frozen=True)
class SurfaceMetadata:
    """
    Shape and resolution of one permeable surface, a sphere with n_points or a box with n_cells.
    """

    surface_id: int
    surface_type: str
    center: tuple[float, float, float] | None = None
    radius: float | None = None
    n_points: int | None = None
    min_corner: tuple[float, float, float] | None = None
    max_corner: tuple[float, float, float] | None = None
    n_cells: tuple[int, int, int] | None = None
    open_faces: tuple[str, ...] = ()

    def __post_init__(self):
        if (
            not _is_integer(self.surface_id)
            or not 0 <= int(self.surface_id) <= np.iinfo(np.int32).max
        ):
            raise ValueError("surface_id must be a nonnegative int32")
        object.__setattr__(self, "surface_id", int(self.surface_id))

        if self.surface_type not in {"sphere", "box"}:
            raise ValueError("surface_type must be one of ['box', 'sphere']")

        if self.surface_type == "sphere":
            if not _is_integer(self.n_points) or int(self.n_points) < 32:
                raise ValueError("sphere.n_points must be an integer >= 32")
            object.__setattr__(self, "n_points", int(self.n_points))
            object.__setattr__(self, "center", _surface_vector3(self.center, "sphere.center"))

            try:
                radius = float(self.radius)
            except (TypeError, ValueError) as exc:
                raise ValueError("sphere.radius must be finite and positive") from exc
            if not np.isfinite(radius) or radius <= 0.0:
                raise ValueError("sphere.radius must be finite and positive")
            object.__setattr__(self, "radius", radius)

            if (
                any(
                    value is not None
                    for value in (self.min_corner, self.max_corner, self.n_cells)
                )
                or self.open_faces
            ):
                raise ValueError("sphere metadata cannot define box fields")
            object.__setattr__(self, "open_faces", ())
            return

        if self.center is not None or self.radius is not None or self.n_points is not None:
            raise ValueError("box metadata cannot define sphere fields")

        min_corner = _surface_vector3(self.min_corner, "box.min_corner")
        max_corner = _surface_vector3(self.max_corner, "box.max_corner")
        if any(lower >= upper for lower, upper in zip(min_corner, max_corner)):
            raise ValueError("box.min_corner must be less than box.max_corner in every direction")
        object.__setattr__(self, "min_corner", min_corner)
        object.__setattr__(self, "max_corner", max_corner)

        try:
            cells = tuple(self.n_cells) if self.n_cells is not None else ()
        except TypeError as exc:
            raise ValueError(
                "box.n_cells must contain exactly three integers >= 1"
            ) from exc
        if len(cells) != 3 or any(
            not _is_integer(value) or int(value) < 1 for value in cells
        ):
            raise ValueError("box.n_cells must contain exactly three integers >= 1")
        object.__setattr__(self, "n_cells", tuple(int(value) for value in cells))

        face_order = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
        try:
            open_faces = tuple(self.open_faces)
        except TypeError as exc:
            raise ValueError(
                "box.open_faces must contain unique names from "
                "['x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max']"
            ) from exc
        if (
            isinstance(self.open_faces, str)
            or any(not isinstance(face, str) for face in open_faces)
            or len(set(open_faces)) != len(open_faces)
            or any(face not in face_order for face in open_faces)
        ):
            raise ValueError(
                "box.open_faces must contain unique names from "
                "['x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max']"
            )
        if len(open_faces) == len(face_order):
            raise ValueError("box.open_faces must keep at least one face")
        object.__setattr__(
            self,
            "open_faces",
            tuple(face for face in face_order if face in open_faces),
        )

    @property
    def point_count(self) -> int:
        """
        Number of points of the surface, without the open faces of a box.
        """

        if self.surface_type == "sphere":
            assert self.n_points is not None
            return self.n_points

        assert self.n_cells is not None
        nx, ny, nz = self.n_cells
        face_counts = (
            ("x_min", ny * nz),
            ("x_max", ny * nz),
            ("y_min", nx * nz),
            ("y_max", nx * nz),
            ("z_min", nx * ny),
            ("z_max", nx * ny),
        )
        return sum(count for face, count in face_counts if face not in self.open_faces)


@dataclass(frozen=True)
class SurfaceSet:
    """
    One to four permeable surfaces and the offsets of their points in the stream.
    """

    surfaces: tuple[SurfaceMetadata, ...]
    surface_offsets: tuple[int, ...]

    def __post_init__(self):
        try:
            surfaces = tuple(self.surfaces)
        except TypeError as exc:
            raise ValueError("surfaces must contain between one and four entries") from exc
        if not 1 <= len(surfaces) <= 4:
            raise ValueError("surfaces must contain between one and four entries")
        if any(not isinstance(surface, SurfaceMetadata) for surface in surfaces):
            raise ValueError("surfaces must contain SurfaceMetadata values")
        object.__setattr__(self, "surfaces", surfaces)

        surface_ids = tuple(surface.surface_id for surface in surfaces)
        if len(set(surface_ids)) != len(surface_ids):
            raise ValueError("surface_id values must be unique")
        if surface_ids != tuple(sorted(surface_ids)):
            raise ValueError("surfaces must be ordered by ascending surface_id")
        if sum(surface.surface_type == "sphere" for surface in surfaces) > 1:
            raise ValueError("surfaces may contain at most one sphere")
        if sum(surface.surface_type == "box" for surface in surfaces) > 3:
            raise ValueError("surfaces may contain at most three boxes")

        try:
            offsets = tuple(self.surface_offsets)
        except TypeError as exc:
            raise ValueError(
                "surface_offsets must contain one integer boundary per surface plus one"
            ) from exc
        if len(offsets) != len(surfaces) + 1 or any(
            not _is_integer(value) for value in offsets
        ):
            raise ValueError(
                "surface_offsets must contain one integer boundary per surface plus one"
            )
        offsets = tuple(int(value) for value in offsets)
        object.__setattr__(self, "surface_offsets", offsets)

        expected_offset = 0
        for index, surface in enumerate(surfaces):
            if offsets[index] != expected_offset:
                raise ValueError(
                    "surface_offsets must form contiguous ranges matching each surface point count"
                )
            expected_offset += surface.point_count
        if offsets[-1] != expected_offset:
            raise ValueError(
                "surface_offsets must form contiguous ranges matching each surface point count"
            )

    @property
    def global_size(self) -> int:
        """
        Total number of surface points.
        """

        return self.surface_offsets[-1]

    def point_range(self, surface_index: int) -> tuple[int, int]:
        """
        Returns the start and stop index of the points of one surface.
        """

        return self.surface_offsets[surface_index], self.surface_offsets[surface_index + 1]


@dataclass
class SourceGeometry:
    """
    Points, normals and area of the source points on this rank.

    Parameters
    ----------
    points, normals : ndarray
        Shape (n_local, 3).
    area : ndarray
        Shape (n_local,).
    global_size : int
        Number of source points on all ranks.
    source_slice : slice
        Local points in the global point order.
    surface_set : SurfaceSet, optional
        Permeable surfaces of the points.
    surface_ids : ndarray, optional
        Surface of each point, shape (n_local,).
    """

    points: Array
    normals: Array
    area: Array
    global_size: int
    source_slice: slice
    surface_set: SurfaceSet | None = None
    surface_ids: Array | None = None


@dataclass
class SourceStep:
    """
    Source data of one timestep on this rank.

    Parameters
    ----------
    time, dt : float
        Time and timestep of the source step.
    p, p_dot : ndarray
        Pressure and its time derivative, shape (n_local,).
    u, u_dot : ndarray, optional
        Velocity vectors and their time derivative, shape (n_local, 3).
    rho, rho_dot : ndarray, optional
        Density and its time derivative, shape (n_local,).
    """

    step_index: int
    write_step: int
    time: float
    dt: float
    p: Array
    p_dot: Array
    source_slice: slice
    metadata: dict[str, Any] | None = None
    u: Array | None = None
    u_dot: Array | None = None
    rho: Array | None = None
    rho_dot: Array | None = None


@dataclass
class SourceStepPair:
    """
    Previous and current source step of one interpolation interval.
    """

    previous: SourceStep
    current: SourceStep


@dataclass
class ReceiverSet:
    """
    Receiver points of shape (n_receivers, 3) with an optional cell topology.
    """

    points: Array
    topology: Array | None = None

    @property
    def count(self):
        return int(self.points.shape[0])


@dataclass(frozen=True)
class PropagationBounds:
    """
    Smallest and largest propagation delay over all receivers.
    receiver_min_delay and receiver_max_delay hold them for each receiver, shape (n_receivers,).
    """

    t_min_delay: float
    t_max_delay: float
    receiver_min_delay: Array | None = None
    receiver_max_delay: Array | None = None


@dataclass
class AcousticBlock:
    """
    p_acou, p_loading and p_thickness of one batch of receivers at one output time, shape (n_batch,).
    """

    time_index: int
    time_value: float
    observer_slice: slice
    p_acou: Array
    p_loading: Array | None = None
    p_thickness: Array | None = None
