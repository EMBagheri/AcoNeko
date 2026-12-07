"""
Uniform timestep and low-pass filter for an HDF5 source file.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from .data import AconekoConfig, Hdf5SourceConfig, SourceConfig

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

        if self.mpi_context.is_parallel:
            self._run_hdf5_preprocessing_parallel(hdf5_cfg, processed_file)
        else:
            self._run_hdf5_preprocessing_serial(hdf5_cfg, processed_file)

        self.mpi_context.barrier()
        return self._config_with_processed_source(processed_file)

    def _run_hdf5_preprocessing_serial(self, hdf5_cfg: Hdf5SourceConfig, processed_file: Path):
        source_file = Path(hdf5_cfg.source_file)
        if not source_file.exists():
            raise FileNotFoundError(f"Source HDF5 file not found: {source_file}")

        step_indices, tau, pressures, pressure_derivatives, static_data = _read_hdf5_source_series(
            hdf5_cfg,
            permeable_contract=self._uses_permeable_contract(),
        )
        tau = np.asarray(tau, dtype=float)
        pressures = np.asarray(pressures, dtype=float)
        pressure_derivatives = np.asarray(pressure_derivatives, dtype=float)
        permeable_series = self._read_permeable_series(hdf5_cfg, step_indices)
        if self._uses_permeable_contract():
            _validate_loaded_permeable_series(
                step_indices=step_indices,
                pressures=pressures,
                pressure_derivatives=pressure_derivatives,
                permeable_series=permeable_series,
            )

        if hdf5_cfg.time_interpolation.enabled:
            input_tau = tau
            tau, pressures, pressure_derivatives = _interpolate_to_uniform_tau(
                tau=input_tau,
                pressures=pressures,
                pressure_derivatives=pressure_derivatives,
            )
            permeable_series = {
                name: _interp_time_series(input_tau, tau, values)
                for name, values in permeable_series.items()
            }

        dt = _validate_and_get_dt(tau)

        if hdf5_cfg.filter.enabled:
            pressures, pressure_derivatives = _filter_pressure_pair(
                hdf5_cfg=hdf5_cfg,
                dt=dt,
                pressures=pressures,
                pressure_derivatives=pressure_derivatives,
            )
            permeable_series = _filter_additional_series(
                hdf5_cfg=hdf5_cfg,
                dt=dt,
                series=permeable_series,
            )

        _write_processed_hdf5_serial(
            output_file=processed_file,
            source_file=source_file,
            static_data=static_data,
            step_indices=step_indices,
            tau=tau,
            dt=dt,
            pressures=pressures,
            pressure_derivatives=pressure_derivatives,
            additional_series=permeable_series,
        )

    def _run_hdf5_preprocessing_parallel(self, hdf5_cfg: Hdf5SourceConfig, processed_file: Path):
        if not h5py.get_config().mpi:
            raise RuntimeError(
                "MPI-parallel HDF5 preprocessing requires h5py built with MPI support."
            )

        source_file = Path(hdf5_cfg.source_file)
        if not source_file.exists():
            raise FileNotFoundError(f"Source HDF5 file not found: {source_file}")

        step_indices, tau, source_shape, static_data = _read_hdf5_source_metadata(
            hdf5_cfg,
            permeable_contract=self._uses_permeable_contract(),
        )
        tau = np.asarray(tau, dtype=float)
        if len(source_shape) != 1:
            raise ValueError(
                "MPI-parallel HDF5 preprocessing expects 1D p and p_dot datasets. "
                f"Got shape={source_shape}."
            )

        n_points = int(source_shape[0])
        layout = self.mpi_context.split_source_range(n_points)
        start = int(layout.local_start)
        stop = int(layout.local_start + layout.local_count)

        pressures, pressure_derivatives = _read_hdf5_source_series_slab(
            hdf5_cfg=hdf5_cfg,
            step_indices=step_indices,
            start=start,
            stop=stop,
        )
        permeable_shapes = self._permeable_series_shapes(hdf5_cfg, step_indices)
        permeable_series = _read_hdf5_named_series_slab(
            hdf5_cfg=hdf5_cfg,
            step_indices=step_indices,
            names=tuple(permeable_shapes),
            start=start,
            stop=stop,
        )
        if self._uses_permeable_contract():
            _validate_loaded_permeable_series(
                step_indices=step_indices,
                pressures=pressures,
                pressure_derivatives=pressure_derivatives,
                permeable_series=permeable_series,
            )

        if hdf5_cfg.time_interpolation.enabled:
            input_tau = tau
            tau, pressures, pressure_derivatives = _interpolate_to_uniform_tau(
                tau=input_tau,
                pressures=pressures,
                pressure_derivatives=pressure_derivatives,
            )
            permeable_series = {
                name: _interp_time_series(input_tau, tau, values)
                for name, values in permeable_series.items()
            }

        dt = _validate_and_get_dt(tau)

        if hdf5_cfg.filter.enabled:
            pressures, pressure_derivatives = _filter_pressure_pair(
                hdf5_cfg=hdf5_cfg,
                dt=dt,
                pressures=pressures,
                pressure_derivatives=pressure_derivatives,
            )
            permeable_series = _filter_additional_series(
                hdf5_cfg=hdf5_cfg,
                dt=dt,
                series=permeable_series,
            )

        _write_processed_hdf5_parallel(
            output_file=processed_file,
            source_file=source_file,
            mpi_context=self.mpi_context,
            static_data=static_data,
            step_indices=step_indices,
            tau=tau,
            dt=dt,
            source_shape=source_shape,
            local_start=start,
            local_stop=stop,
            pressures=pressures,
            pressure_derivatives=pressure_derivatives,
            additional_shapes=permeable_shapes,
            additional_series=permeable_series,
        )

    def _config_with_processed_source(self, processed_file: Path):
        hdf5_cfg = self.config.source.hdf5
        if hdf5_cfg is None:
            return self.config
        new_hdf5 = replace(hdf5_cfg, source_file=processed_file)
        new_source = SourceConfig(mode="hdf5_batch", hdf5=new_hdf5, adios2=None)
        return replace(self.config, source=new_source)

    def _uses_permeable_contract(self):
        return self.config.acoustic_analogy.model == "fwh_permeable"

    def _permeable_series_shapes(
        self,
        hdf5_cfg: Hdf5SourceConfig,
        step_indices: list[int],
    ):
        if not self._uses_permeable_contract():
            return {}
        return _permeable_series_shapes(hdf5_cfg, step_indices)

    def _read_permeable_series(
        self,
        hdf5_cfg: Hdf5SourceConfig,
        step_indices: list[int],
    ):
        shapes = self._permeable_series_shapes(hdf5_cfg, step_indices)
        if not shapes:
            return {}
        return _read_hdf5_named_series_slab(
            hdf5_cfg=hdf5_cfg,
            step_indices=step_indices,
            names=tuple(shapes),
            start=0,
            stop=int(next(iter(shapes.values()))[0]),
        )


def _processed_file_name(source_file: str | Path):
    source_path = Path(source_file)
    return source_path.with_name("processed_" + source_path.name)


def _read_hdf5_source_metadata(
    hdf5_cfg: Hdf5SourceConfig,
    *,
    permeable_contract: bool = False,
):
    source_file = Path(hdf5_cfg.source_file)
    with h5py.File(source_file, "r") as h5:
        if "static" not in h5:
            raise KeyError(f"Source file '{source_file}' is missing /static.")

        if permeable_contract:
            for name in ("static/points", "static/normals", "static/area"):
                if name not in h5:
                    raise KeyError(f"Source file '{source_file}' is missing /{name}.")
            points_shape = h5["static/points"].shape
            if len(points_shape) != 2 or points_shape[1] != 3:
                raise ValueError("/static/points must have shape (n_source, 3).")
            if h5["static/normals"].shape != points_shape:
                raise ValueError("/static/normals must have the same shape as /static/points.")
            area_shape = h5["static/area"].shape
            if len(area_shape) != 1 or area_shape[0] != points_shape[0]:
                raise ValueError("/static/area must have shape (n_source,).")
            from .source_readers import _validate_permeable_static_values

            _validate_permeable_static_values(h5)
        static_data = {name: h5[f"static/{name}"][:] for name in h5["static"].keys()}

        available = sorted(
            int(key.split("_", 1)[1])
            for key in h5.keys()
            if key.startswith("timestep_") and key.split("_", 1)[1].isdigit()
        )
        if not available:
            raise ValueError(f"Source file '{source_file}' contains no timestep_i groups.")

        end_step = (
            hdf5_cfg.end_step
            if hdf5_cfg.end_step is not None
            else available[-1]
        )
        step_indices = list(
            range(
                int(hdf5_cfg.start_step),
                int(end_step) + 1,
                int(hdf5_cfg.stride),
            )
        )
        available_set = set(available)
        missing = [step for step in step_indices if step not in available_set]
        if missing:
            raise KeyError(
                f"Source file '{source_file.resolve()}' is missing requested "
                f"group '/timestep_{missing[0]}'."
            )
        if len(step_indices) < 2:
            raise ValueError("HDF5 preprocessing requires at least two selected timesteps.")

        tau: list[float] = []
        dt_values: list[float] = []
        source_shape = None
        density_present: bool | None = None
        for step in step_indices:
            group_name = f"timestep_{step}"
            group = h5[group_name]
            if permeable_contract:
                from .source_readers import _validate_permeable_dynamic_group

                present, time_value, dt_value = _validate_permeable_dynamic_group(
                    group,
                    group_name,
                    n_source=int(h5["static/points"].shape[0]),
                )
                if density_present is None:
                    density_present = present
                elif present != density_present:
                    raise ValueError(
                        "Permeable density datasets are not in every selected "
                        "timestep, presence changes "
                        f"at {group_name}."
                    )
                tau.append(time_value)
                dt_values.append(dt_value)
                if source_shape is None:
                    source_shape = tuple(group["p"].shape)
                continue

            from .source_readers import _validate_curle_dynamic_group

            _validate_curle_dynamic_group(
                group,
                group_name,
                n_source=int(h5["static/points"].shape[0]),
                source_file=source_file,
            )
            if source_shape is None:
                source_shape = tuple(group["p"].shape)
            elif tuple(group["p"].shape) != source_shape:
                raise ValueError(f"{group_name}: p shape differs from the first selected timestep.")
            tau.append(float(group.attrs["time"]))

        if permeable_contract:
            from .source_readers import _validate_permeable_time_series

            time_differences = np.diff(np.asarray(tau, dtype=float))
            if np.any(time_differences <= 0.0):
                raise ValueError("Source time vector must be strictly increasing.")
            if not hdf5_cfg.time_interpolation.enabled:
                _validate_permeable_time_series(step_indices, tau, dt_values)
        else:
            from .source_readers import _validate_curle_time_series

            _validate_curle_time_series(
                step_indices,
                tau,
                source_file=source_file,
                require_fixed_dt=not hdf5_cfg.time_interpolation.enabled,
            )

    if source_shape is None:
        raise ValueError("No valid HDF5 source shape found.")
    return step_indices, tau, source_shape, static_data


def _read_hdf5_source_series(
    hdf5_cfg: Hdf5SourceConfig,
    *,
    permeable_contract: bool = False,
):
    step_indices, tau, source_shape, static_data = _read_hdf5_source_metadata(
        hdf5_cfg,
        permeable_contract=permeable_contract,
    )
    pressures, pressure_derivatives = _read_hdf5_source_series_slab(
        hdf5_cfg=hdf5_cfg,
        step_indices=step_indices,
        start=0,
        stop=int(source_shape[0]),
    )
    return step_indices, tau, pressures, pressure_derivatives, static_data


def _read_hdf5_source_series_slab(
    *,
    hdf5_cfg: Hdf5SourceConfig,
    step_indices: list[int],
    start: int,
    stop: int,
):
    source_file = Path(hdf5_cfg.source_file)
    local_count = int(stop) - int(start)
    pressures = []
    pressure_derivatives = []

    with h5py.File(source_file, "r") as h5:
        for step in step_indices:
            group = h5[f"timestep_{step}"]
            if local_count > 0:
                p = np.asarray(group["p"][start:stop], dtype=float)
                p_dot = np.asarray(group["p_dot"][start:stop], dtype=float)
            else:
                p = np.empty((0,), dtype=float)
                p_dot = np.empty((0,), dtype=float)
            pressures.append(p)
            pressure_derivatives.append(p_dot)

    return np.asarray(pressures, dtype=float), np.asarray(pressure_derivatives, dtype=float)


def _permeable_series_shapes(
    hdf5_cfg: Hdf5SourceConfig,
    step_indices: list[int],
):
    source_file = Path(hdf5_cfg.source_file)
    with h5py.File(source_file, "r") as h5:
        first_group = h5[f"timestep_{step_indices[0]}"]
        names = ["u", "u_dot"]
        if "rho" in first_group:
            names.extend(("rho", "rho_dot"))
        return {name: tuple(first_group[name].shape) for name in names}


def _read_hdf5_named_series_slab(
    *,
    hdf5_cfg: Hdf5SourceConfig,
    step_indices: list[int],
    names: tuple[str, ...],
    start: int,
    stop: int,
):
    if not names:
        return {}

    source_file = Path(hdf5_cfg.source_file)
    local_count = int(stop) - int(start)
    series: dict[str, list[Array]] = {name: [] for name in names}

    with h5py.File(source_file, "r") as h5:
        for step in step_indices:
            group = h5[f"timestep_{step}"]
            for name in names:
                dataset = group[name]
                if local_count > 0:
                    values = np.asarray(dataset[start:stop], dtype=float)
                else:
                    values = np.empty((0,) + tuple(dataset.shape[1:]), dtype=float)
                series[name].append(values)

    return {
        name: np.asarray(values, dtype=float)
        for name, values in series.items()
    }


def _validate_loaded_permeable_series(
    *,
    step_indices: list[int],
    pressures: Array,
    pressure_derivatives: Array,
    permeable_series: dict[str, Array],
):
    from .source_readers import validate_permeable_step_values

    rho = permeable_series.get("rho")
    rho_dot = permeable_series.get("rho_dot")
    for position, step in enumerate(step_indices):
        validate_permeable_step_values(
            f"timestep_{step}",
            p=pressures[position],
            p_dot=pressure_derivatives[position],
            u=permeable_series["u"][position],
            u_dot=permeable_series["u_dot"][position],
            rho=None if rho is None else rho[position],
            rho_dot=None if rho_dot is None else rho_dot[position],
        )


def _interpolate_to_uniform_tau(tau: Array, pressures: Array, pressure_derivatives: Array):
    uniform_tau = np.linspace(float(tau[0]), float(tau[-1]), tau.size)
    pressure_out = _interp_time_series(tau, uniform_tau, pressures)
    pressure_derivative_out = _interp_time_series(tau, uniform_tau, pressure_derivatives)
    return uniform_tau, pressure_out, pressure_derivative_out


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


def _filter_pressure_pair(
    *,
    hdf5_cfg: Hdf5SourceConfig,
    dt: float,
    pressures: Array,
    pressure_derivatives: Array,
):
    cutoff = hdf5_cfg.filter.cutoff_frequency
    if cutoff is None:
        raise ValueError("source.hdf5.filter.cutoff_frequency is required when filtering is enabled.")
    pressures = _butter_lowpass_filter(
        data=pressures,
        cutoff_frequency=float(cutoff),
        sampling_frequency=1.0 / dt,
        order=int(hdf5_cfg.filter.order),
    )
    pressure_derivatives = _butter_lowpass_filter(
        data=pressure_derivatives,
        cutoff_frequency=float(cutoff),
        sampling_frequency=1.0 / dt,
        order=int(hdf5_cfg.filter.order),
    )
    return pressures, pressure_derivatives


def _filter_additional_series(
    *,
    hdf5_cfg: Hdf5SourceConfig,
    dt: float,
    series: dict[str, Array],
):
    if not series:
        return {}
    cutoff = hdf5_cfg.filter.cutoff_frequency
    if cutoff is None:
        raise ValueError("source.hdf5.filter.cutoff_frequency is required when filtering is enabled.")
    return {
        name: _butter_lowpass_filter(
            data=values,
            cutoff_frequency=float(cutoff),
            sampling_frequency=1.0 / dt,
            order=int(hdf5_cfg.filter.order),
        )
        for name, values in series.items()
    }


def _butter_lowpass_filter(data: Array, cutoff_frequency: float, sampling_frequency: float, order: int):
    if np.asarray(data).size == 0:
        return np.array(data, copy=True)

    try:
        from scipy.signal import butter, filtfilt
    except Exception as exc:  
        raise RuntimeError("HDF5 filtering requires scipy.signal.") from exc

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


def _write_processed_hdf5_serial(
    *,
    output_file: Path,
    source_file: Path,
    static_data: dict[str, Array],
    step_indices: list[int],
    tau: Array,
    dt: float,
    pressures: Array,
    pressure_derivatives: Array,
    additional_series: dict[str, Array] | None = None,
):
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_file, "w") as h5:
        static = h5.create_group("static")
        _copy_source_attributes(source_file, h5, static)
        for name, values in static_data.items():
            static.create_dataset(name, data=values)

        for i, step in enumerate(step_indices):
            group = h5.create_group(f"timestep_{step}")
            group.create_dataset("p", data=pressures[i])
            group.create_dataset("p_dot", data=pressure_derivatives[i])
            for name, values in (additional_series or {}).items():
                group.create_dataset(name, data=values[i])
            group.attrs["time"] = float(tau[i])
            group.attrs["DT"] = float(dt)

        h5.create_dataset("tau", data=np.asarray(tau, dtype=float))
        h5.attrs["DT"] = float(dt)


def _write_processed_hdf5_parallel(
    *,
    output_file: Path,
    source_file: Path,
    mpi_context: MpiContext,
    static_data: dict[str, Array],
    step_indices: list[int],
    tau: Array,
    dt: float,
    source_shape: tuple[int, ...],
    local_start: int,
    local_stop: int,
    pressures: Array,
    pressure_derivatives: Array,
    additional_shapes: dict[str, tuple[int, ...]] | None = None,
    additional_series: dict[str, Array] | None = None,
):
    if mpi_context.is_root:
        output_file.parent.mkdir(parents=True, exist_ok=True)
    mpi_context.barrier()

    kwargs = mpi_context.hdf5_file_kwargs(parallel_io=True)
    with h5py.File(output_file, "w", **kwargs) as h5:
        static = h5.create_group("static")
        _copy_source_attributes(source_file, h5, static)
        for name, values in static_data.items():
            values = np.asarray(values)
            dset = static.create_dataset(name, shape=values.shape, dtype=values.dtype)
            if mpi_context.is_root:
                dset[...] = values

        for i, step in enumerate(step_indices):
            group = h5.create_group(f"timestep_{step}")
            p_dataset = group.create_dataset("p", shape=source_shape, dtype=float)
            p_dot_dataset = group.create_dataset("p_dot", shape=source_shape, dtype=float)
            additional_datasets = {
                name: group.create_dataset(name, shape=shape, dtype=float)
                for name, shape in (additional_shapes or {}).items()
            }
            group.attrs["time"] = float(tau[i])
            group.attrs["DT"] = float(dt)

            if local_stop > local_start:
                p_dataset[local_start:local_stop] = pressures[i]
                p_dot_dataset[local_start:local_stop] = pressure_derivatives[i]
                for name, dataset in additional_datasets.items():
                    dataset[local_start:local_stop] = additional_series[name][i]

        tau_dataset = h5.create_dataset("tau", shape=np.asarray(tau).shape, dtype=float)
        if mpi_context.is_root:
            tau_dataset[...] = np.asarray(tau, dtype=float)
        h5.attrs["DT"] = float(dt)
