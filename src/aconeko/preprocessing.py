"""
Uniform timestep and low-pass filter for an HDF5 source file.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, filtfilt

from .data import Hdf5SourceConfig, SourceLayout
from .mpi_utils import MpiContext
from .source_checks import validate_permeable_step_values


Array = np.ndarray


def write_processed_copy(
    file: h5py.File,
    steps: list[int],
    hdf5_config: Hdf5SourceConfig,
    permeable: bool,
    mpi_context: MpiContext,
):
    """
    Writes the steps of the source file with a uniform timestep and the low-pass filter if enabled to processed_<name>.

    Parameters
    ----------
    file : h5py.File
        Source file, open and checked by the HDF5 source reader.
    steps : list of int
        Numbers of the timestep groups to copy.
    hdf5_config : Hdf5SourceConfig
        Settings of source_file, filter and time_interpolation.
    permeable : bool
        Copy u, u_dot and, if present, rho and rho_dot as well.
    mpi_context : MpiContext
        Ranks that share the source points.

    Returns
    -------
    Path
        Path of the processed copy.
    """

    if mpi_context.is_parallel and not h5py.get_config().mpi:
        raise RuntimeError(
            "MPI-parallel HDF5 preprocessing requires h5py built with MPI support."
        )

    first_group = file[f"timestep_{steps[0]}"]
    names = ("p", "p_dot")
    if permeable:
        names += ("u", "u_dot") + (("rho", "rho_dot") if "rho" in first_group else ())
    tau = np.array([float(file[f"timestep_{step}"].attrs["time"]) for step in steps], dtype=float)
    layout = mpi_context.split_source_range(int(first_group["p"].shape[0]))
    series = _read_hdf5_series_slab(file, steps, names, layout)
    if permeable:
        _validate_loaded_permeable_series(steps, series)

    if hdf5_config.time_interpolation.enabled:
        uniform_tau = np.linspace(float(tau[0]), float(tau[-1]), tau.size)
        series = {name: _interp_time_series(tau, uniform_tau, values) for name, values in series.items()}
        tau = uniform_tau

    dt = _validate_and_get_dt(tau)

    if hdf5_config.filter.enabled:
        series = {
            name: _butter_lowpass_filter(
                data=values,
                cutoff_frequency=float(hdf5_config.filter.cutoff_frequency),
                sampling_frequency=1.0 / dt,
                order=int(hdf5_config.filter.order),
            )
            for name, values in series.items()
        }

    source_path = Path(hdf5_config.source_file)
    processed_file = source_path.with_name("processed_" + source_path.name)
    _write_processed_hdf5(processed_file, file, steps, tau, dt, layout, series, mpi_context)
    mpi_context.barrier()
    return processed_file


def _write_processed_hdf5(
    output_file: Path,
    source: h5py.File,
    step_indices: list[int],
    tau: Array,
    dt: float,
    layout: SourceLayout,
    series: dict[str, Array],
    mpi_context: MpiContext,
):
    if mpi_context.is_root:
        output_file.parent.mkdir(parents=True, exist_ok=True)
    mpi_context.barrier()

    kwargs = mpi_context.hdf5_file_kwargs(parallel_io=mpi_context.is_parallel)
    with h5py.File(output_file, "w", **kwargs) as h5:
        static = h5.create_group("static")
        for name, value in source.attrs.items():
            h5.attrs[name] = value
        for name, value in source["static"].attrs.items():
            static.attrs[name] = value
        for name in source["static"].keys():
            values = np.asarray(source[f"static/{name}"][:])
            dset = static.create_dataset(name, shape=values.shape, dtype=values.dtype)
            if mpi_context.is_root:
                dset[...] = values

        for i, step in enumerate(step_indices):
            group = h5.create_group(f"timestep_{step}")
            for name, values in series.items():
                dataset = group.create_dataset(name, shape=(layout.global_size,) + values.shape[2:], dtype=float)
                if layout.local_count > 0:
                    dataset[layout.local_slice] = values[i]
            group.attrs["time"] = float(tau[i])
            group.attrs["DT"] = float(dt)

        tau_dataset = h5.create_dataset("tau", shape=np.asarray(tau).shape, dtype=float)
        if mpi_context.is_root:
            tau_dataset[...] = np.asarray(tau, dtype=float)
        h5.attrs["DT"] = float(dt)


def _read_hdf5_series_slab(source: h5py.File, step_indices: list[int], names: tuple[str, ...], layout: SourceLayout):
    series: dict[str, list[Array]] = {name: [] for name in names}

    for step in step_indices:
        group = source[f"timestep_{step}"]
        for name in names:
            dataset = group[name]
            if layout.local_count > 0:
                values = np.asarray(dataset[layout.local_slice], dtype=float)
            else:
                values = np.empty((0,) + tuple(dataset.shape[1:]), dtype=float)
            series[name].append(values)

    return {
        name: np.asarray(values, dtype=float)
        for name, values in series.items()
    }


def _validate_loaded_permeable_series(step_indices: list[int], series: dict[str, Array]):
    rho = series.get("rho")
    rho_dot = series.get("rho_dot")
    for position, step in enumerate(step_indices):
        validate_permeable_step_values(
            f"timestep_{step}",
            p=series["p"][position],
            p_dot=series["p_dot"][position],
            u=series["u"][position],
            u_dot=series["u_dot"][position],
            rho=None if rho is None else rho[position],
            rho_dot=None if rho_dot is None else rho_dot[position],
        )


def _interp_time_series(tau: Array, uniform_tau: Array, values: Array):
    flat = values.reshape(values.shape[0], -1)
    if flat.shape[1] == 0:
        return np.empty((uniform_tau.size,) + values.shape[1:], dtype=float)

    indices = np.searchsorted(tau, uniform_tau, side="right") - 1
    indices = np.clip(indices, 0, tau.size - 2)
    t0 = tau[indices]
    t1 = tau[indices + 1]
    weights = (uniform_tau - t0) / (t1 - t0)

    out = (1.0 - weights[:, None]) * flat[indices, :] + weights[:, None] * flat[indices + 1, :]
    return out.reshape((uniform_tau.size,) + values.shape[1:])


def _butter_lowpass_filter(data: Array, cutoff_frequency: float, sampling_frequency: float, order: int):
    if np.asarray(data).size == 0:
        return np.array(data, copy=True)

    nyquist = 0.5 * float(sampling_frequency)
    normal_cutoff = float(cutoff_frequency) / nyquist
    if not 0.0 < normal_cutoff < 1.0:
        raise ValueError(
            "source.hdf5.filter.cutoff_frequency must be between 0 and the Nyquist frequency. "
            f"Got cutoff={cutoff_frequency}, nyquist={nyquist}."
        )
    b, a = butter(int(order), normal_cutoff, btype="low", analog=False)
    padlen = 3 * max(len(a), len(b))
    if data.shape[0] <= padlen:
        raise ValueError(
            "Too few time samples for HDF5 filtering: "
            f"got {data.shape[0]}, need more than {padlen}."
        )
    return filtfilt(b, a, data, axis=0)


def _validate_and_get_dt(tau: Array):
    dt_values = np.diff(tau)
    dt = float(np.mean(dt_values))
    if not np.allclose(dt_values, dt, rtol=1.0e-8, atol=1.0e-12):
        raise ValueError("Preprocessed HDF5 source is not fixed-dt.")
    return dt
