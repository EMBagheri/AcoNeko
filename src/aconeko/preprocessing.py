"""
Uniform timestep and low-pass filter for an HDF5 source file.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
from scipy.signal import butter, filtfilt

from .data import AconekoConfig, Hdf5SourceConfig, SourceConfig, SourceLayout
from .source_checks import (
    available_steps,
    requested_steps,
    validate_curle_steps,
    validate_permeable_static_values,
    validate_permeable_step_values,
    validate_permeable_steps,
    validate_static_layout,
)

if TYPE_CHECKING:
    from .mpi_utils import MpiContext
else:
    MpiContext = Any


Array = np.ndarray


@dataclass
class Hdf5Preprocessor:
    """
    A class to write a processed copy of the HDF5 source if filter or time_interpolation is enabled.
    """

    config: AconekoConfig
    mpi_context: MpiContext

    def run_if_needed(self):
        """
        Returns the configuration with the processed copy as source file, unchanged without one.
        """

        if self.config.source.mode != "hdf5_batch" or self.config.source.hdf5 is None:
            return self.config

        hdf5_cfg = self.config.source.hdf5
        needs_preprocessing = hdf5_cfg.filter.enabled or hdf5_cfg.time_interpolation.enabled
        if not needs_preprocessing:
            return self.config

        processed_file = _processed_file_name(hdf5_cfg.source_file)
        self._run_hdf5_preprocessing(hdf5_cfg, processed_file)
        self.mpi_context.barrier()
        new_hdf5 = replace(hdf5_cfg, source_file=processed_file)
        return replace(self.config, source=SourceConfig(mode="hdf5_batch", hdf5=new_hdf5, adios2=None))

    def _run_hdf5_preprocessing(self, hdf5_cfg: Hdf5SourceConfig, processed_file: Path):
        if self.mpi_context.is_parallel and not h5py.get_config().mpi:
            raise RuntimeError(
                "MPI-parallel HDF5 preprocessing requires h5py built with MPI support."
            )

        source_file = Path(hdf5_cfg.source_file)
        if not source_file.exists():
            raise FileNotFoundError(f"Source HDF5 file not found: {source_file}")

        permeable = self.config.acoustic_analogy.model == "fwh_permeable"
        step_indices, tau, source_shape, names, static_data = _read_hdf5_source_metadata(hdf5_cfg, permeable)
        tau = np.asarray(tau, dtype=float)
        if self.mpi_context.is_parallel and len(source_shape) != 1:
            raise ValueError(
                "MPI-parallel HDF5 preprocessing expects 1D p and p_dot datasets. "
                f"Got shape={source_shape}."
            )

        layout = self.mpi_context.split_source_range(int(source_shape[0]))
        series = _read_hdf5_series_slab(source_file, step_indices, names, layout)
        if permeable:
            _validate_loaded_permeable_series(step_indices, series)

        if hdf5_cfg.time_interpolation.enabled:
            uniform_tau = np.linspace(float(tau[0]), float(tau[-1]), tau.size)
            series = {name: _interp_time_series(tau, uniform_tau, values) for name, values in series.items()}
            tau = uniform_tau

        dt = _validate_and_get_dt(tau)

        if hdf5_cfg.filter.enabled:
            cutoff = hdf5_cfg.filter.cutoff_frequency
            if cutoff is None:
                raise ValueError("source.hdf5.filter.cutoff_frequency is required when filtering is enabled.")
            series = {
                name: _butter_lowpass_filter(
                    data=values,
                    cutoff_frequency=float(cutoff),
                    sampling_frequency=1.0 / dt,
                    order=int(hdf5_cfg.filter.order),
                )
                for name, values in series.items()
            }

        self._write_processed_hdf5(processed_file, source_file, static_data, step_indices, tau, dt, layout, series)

    def _write_processed_hdf5(
        self,
        output_file: Path,
        source_file: Path,
        static_data: dict[str, Array],
        step_indices: list[int],
        tau: Array,
        dt: float,
        layout: SourceLayout,
        series: dict[str, Array],
    ):
        if self.mpi_context.is_root:
            output_file.parent.mkdir(parents=True, exist_ok=True)
        self.mpi_context.barrier()

        kwargs = self.mpi_context.hdf5_file_kwargs(parallel_io=self.mpi_context.is_parallel)
        with h5py.File(output_file, "w", **kwargs) as h5:
            static = h5.create_group("static")
            _copy_source_attributes(source_file, h5, static)
            for name, values in static_data.items():
                values = np.asarray(values)
                dset = static.create_dataset(name, shape=values.shape, dtype=values.dtype)
                if self.mpi_context.is_root:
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
            if self.mpi_context.is_root:
                tau_dataset[...] = np.asarray(tau, dtype=float)
            h5.attrs["DT"] = float(dt)


def _processed_file_name(source_file: str | Path):
    source_path = Path(source_file)
    return source_path.with_name("processed_" + source_path.name)


def _read_hdf5_source_metadata(hdf5_cfg: Hdf5SourceConfig, permeable: bool):
    source_file = Path(hdf5_cfg.source_file)
    interpolate = hdf5_cfg.time_interpolation.enabled
    with h5py.File(source_file, "r") as h5:
        if "static" not in h5:
            raise KeyError(f"Source file '{source_file}' is missing /static.")

        if permeable:
            validate_static_layout(h5, source_file)
            validate_permeable_static_values(h5)
        static_data = {name: h5[f"static/{name}"][:] for name in h5["static"].keys()}

        available = available_steps(h5, source_file)
        end_step = hdf5_cfg.end_step if hdf5_cfg.end_step is not None else available[-1]
        step_indices = requested_steps(available, hdf5_cfg.start_step, end_step, hdf5_cfg.stride, source_file)
        if len(step_indices) < 2:
            raise ValueError("HDF5 preprocessing requires at least two selected timesteps.")

        first_group = h5[f"timestep_{step_indices[0]}"]
        if permeable:
            tau = validate_permeable_steps(h5, step_indices, fixed_dt=not interpolate)
            names = ("p", "p_dot", "u", "u_dot") + (("rho", "rho_dot") if "rho" in first_group else ())
        else:
            tau = validate_curle_steps(h5, step_indices, source_file=source_file, require_fixed_dt=not interpolate)
            names = ("p", "p_dot")
        source_shape = tuple(first_group["p"].shape)
    return step_indices, tau, source_shape, names, static_data


def _read_hdf5_series_slab(source_file: Path, step_indices: list[int], names: tuple[str, ...], layout: SourceLayout):
    series: dict[str, list[Array]] = {name: [] for name in names}

    with h5py.File(source_file, "r") as h5:
        for step in step_indices:
            group = h5[f"timestep_{step}"]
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
    tau = np.asarray(tau, dtype=float)
    if tau.ndim != 1 or tau.size < 2:
        raise ValueError("tau must contain at least two entries.")
    dt_values = np.diff(tau)
    dt = float(np.mean(dt_values))
    if dt <= 0.0:
        raise ValueError("Source time vector must be strictly increasing.")
    if not np.allclose(dt_values, dt, rtol=1.0e-8, atol=1.0e-12):
        raise ValueError("Preprocessed HDF5 source is not fixed-dt.")
    return dt


def _copy_source_attributes(source_file: Path, root: h5py.File, static: h5py.Group):
    with h5py.File(source_file, "r") as source:
        for name, value in source.attrs.items():
            root.attrs[name] = value
        for name, value in source["static"].attrs.items():
            static.attrs[name] = value
