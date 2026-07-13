"""
Configuration dataclasses and the arrays of SourceGeometry, SourceStep, ReceiverSet and AcousticBlock.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


Array = np.ndarray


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

    enabled: bool = False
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
class ReceiverConfig:

    type: str
    method: str | None = None
    point: PointReceiverConfig | None = None
    from_existing_mesh: ExistingMeshReceiverConfig | None = None
    from_corners: CornersReceiverConfig | None = None


@dataclass(frozen=True)
class OutputUpdateConfig:

    enabled: bool = True
    flush_interval_steps: int = 1
    xdmf_update_interval_steps: int | None = None
    reduction_block_size: int = 1  # Output timesteps per reduction
    atomic_npz: bool = True


@dataclass(frozen=True)
class OutputConfig:

    format: str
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
class SimulationConfig:
    run_mode: str = "offline"


@dataclass(frozen=True)
class ProfilingConfig:

    enabled: bool = False


@dataclass(frozen=True)
class AconekoConfig:

    simulation: SimulationConfig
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


@dataclass
class SourceGeometry:
    """
    Points, normals and area of the source points on this rank.
    """

    points: Array
    normals: Array
    area: Array
    global_size: int
    source_slice: slice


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
