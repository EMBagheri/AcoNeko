"""
Source readers for the HDF5 file of an offline run and the ADIOS2 stream of an online run.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from .data import (
    AconekoConfig,
    SourceGeometry,
    SourceLayout,
    SourceStep,
    SurfaceMetadata,
    SurfaceSet,
)
from .source_checks import (
    available_steps,
    check_finite,
    finite_scalar_attribute,
    requested_steps,
    validate_curle_steps,
    validate_permeable_static_values,
    validate_permeable_step_values,
    validate_permeable_steps,
    validate_static_layout,
)

try:
    import adios2.bindings as adios2
except Exception:
    adios2 = None


Array = np.ndarray

_HDF5_SURFACE_SCHEMA_ATTRIBUTE = "aconeko_surface_schema"
_HDF5_SURFACE_SCHEMA_NAME = "aconeko.permeable_surface_set"
_HDF5_SURFACE_SCHEMA_VERSION = 1

_ADIOS2_TYPE_NAMES = {
    "double": "float64",
    "float": "float32",
    "int32_t": "int32",
    "uint32_t": "uint32",
    "int64_t": "int64",
    "uint64_t": "uint64",
}
_PERMEABLE_STEP_VARIABLES = ("p", "p_dot", "u_x", "u_y", "u_z", "u_dot_x", "u_dot_y", "u_dot_z")
_BOX_FACES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
_SURFACE_FIELDS = {
    "sphere": ("surface_id", "surface_type", "center", "radius", "n_points"),
    "box": ("surface_id", "surface_type", "min_corner", "max_corner", "n_cells", "open_faces"),
}


def encode_hdf5_surface_set(surface_set: SurfaceSet) -> str:

    if not isinstance(surface_set, SurfaceSet):
        raise TypeError("surface_set must be a SurfaceSet")
    surfaces: list[dict[str, object]] = []
    for surface in surface_set.surfaces:
        fields = {name: getattr(surface, name) for name in _SURFACE_FIELDS[surface.surface_type]}
        surfaces.append({name: list(value) if isinstance(value, tuple) else value for name, value in fields.items()})
    payload = {
        "schema": _HDF5_SURFACE_SCHEMA_NAME,
        "version": _HDF5_SURFACE_SCHEMA_VERSION,
        "surface_offsets": list(surface_set.surface_offsets),
        "surfaces": surfaces,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def decode_hdf5_surface_set(value: object) -> SurfaceSet:

    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("HDF5 permeable surface metadata must be UTF-8 JSON.") from exc
    if not isinstance(value, str):
        raise ValueError("HDF5 permeable surface metadata must be a JSON string.")
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("HDF5 permeable surface metadata is not valid JSON.") from exc
    if not isinstance(payload, dict) or set(payload) != {
        "schema",
        "version",
        "surface_offsets",
        "surfaces",
    }:
        raise ValueError(
            "HDF5 permeable surface metadata must contain exactly schema, "
            "version, surface_offsets, and surfaces."
        )
    if payload["schema"] != _HDF5_SURFACE_SCHEMA_NAME:
        raise ValueError(
            "Unsupported HDF5 permeable surface schema "
            f"'{payload['schema']}'."
        )
    if payload["version"] != _HDF5_SURFACE_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported HDF5 permeable surface schema version "
            f"'{payload['version']}'."
        )
    raw_surfaces = payload["surfaces"]
    if not isinstance(raw_surfaces, list):
        raise ValueError("HDF5 permeable surface metadata 'surfaces' must be a list.")
    surfaces: list[SurfaceMetadata] = []
    for index, raw in enumerate(raw_surfaces):
        if not isinstance(raw, dict):
            raise ValueError(
                f"HDF5 permeable surface metadata entry {index} must be an object."
            )
        surface_type = raw.get("surface_type")
        if surface_type not in ("sphere", "box"):
            raise ValueError(
                f"HDF5 permeable surface metadata entry {index} has unsupported "
                f"surface_type '{surface_type}'."
            )
        if set(raw) != set(_SURFACE_FIELDS[surface_type]):
            raise ValueError(
                f"HDF5 {surface_type} surface metadata entry {index} has unknown or "
                "missing fields."
            )
        surfaces.append(SurfaceMetadata(**raw))
    return SurfaceSet(
        surfaces=tuple(surfaces),
        surface_offsets=payload["surface_offsets"],
    )


def write_hdf5_surface_set(group: h5py.Group, surface_set: SurfaceSet) -> None:

    group.attrs[_HDF5_SURFACE_SCHEMA_ATTRIBUTE] = encode_hdf5_surface_set(surface_set)


def read_hdf5_surface_set(group: h5py.Group) -> SurfaceSet | None:

    if _HDF5_SURFACE_SCHEMA_ATTRIBUTE not in group.attrs:
        return None
    return decode_hdf5_surface_set(group.attrs[_HDF5_SURFACE_SCHEMA_ATTRIBUTE])


def surface_ids_for_layout(surface_set: SurfaceSet, layout: SourceLayout) -> Array:
    """
    Returns the ID of the surface that each local source point belongs to.
    """

    if surface_set.global_size != int(layout.global_size):
        raise ValueError(
            "HDF5 permeable surface metadata global size does not match the "
            f"source layout: {surface_set.global_size} != {int(layout.global_size)}."
        )
    indices = np.arange(layout.local_start, layout.local_stop, dtype=np.int64)
    offsets = np.asarray(surface_set.surface_offsets, dtype=np.int64)
    positions = np.searchsorted(offsets[1:], indices, side="right")
    ids = np.asarray(
        [surface.surface_id for surface in surface_set.surfaces], dtype=np.int32
    )
    return np.ascontiguousarray(ids[positions], dtype=np.int32)


@dataclass(frozen=True)
class StepHandle:

    step_index: int
    write_step: int
    time: float
    dt: float
    metadata: dict | None = None


class SourceReader(ABC):

    def __init__(self, config: AconekoConfig, comm=None):
        self.config = config
        self.comm = comm
        self.permeable = config.acoustic_analogy.model == "fwh_permeable"
        self._local_region_mask: Array | None = None

    @abstractmethod
    def open(self):
        raise NotImplementedError

    @abstractmethod
    def close(self):
        raise NotImplementedError

    @abstractmethod
    def get_global_source_size(self):
        raise NotImplementedError

    @abstractmethod
    def read_static_geometry(self, layout: SourceLayout):
        """
        Reads the points, normals and area of the local source points and keeps those inside source_region.
        """
        raise NotImplementedError

    @abstractmethod
    def iter_step_handles(self):
        raise NotImplementedError

    @abstractmethod
    def read_step(self, handle: StepHandle, layout: SourceLayout):
        """
        Reads p and p_dot of one step for the local source points.
        The permeable FW-H model also needs u, u_dot, rho and rho_dot.
        """
        raise NotImplementedError

    def configure_observer_time_window(self, bounds):
        pass

    def output_step_handles(self):
        return None

    def time_complete(self):
        return None

    def _apply_source_region(self, points: Array):
        region = self.config.source_region
        min_corner = np.asarray(region.min_corner, dtype=float)
        max_corner = np.asarray(region.max_corner, dtype=float)
        return np.all((points >= min_corner) & (points <= max_corner), axis=1)

    def _mask_dynamic_array(self, array: Array):
        if self._local_region_mask is None:
            return array
        return array[self._local_region_mask]

    def _should_print(self):
        return self.comm is None or int(self.comm.Get_rank()) == 0

    def _wall_step(self, handle: StepHandle, source_slice: slice, label: str, p: Array, p_dot: Array):
        check_finite(label, {"p": p, "p_dot": p_dot})
        return SourceStep(
            step_index=handle.step_index,
            write_step=handle.write_step,
            time=handle.time,
            dt=handle.dt,
            p=self._mask_dynamic_array(p),
            p_dot=self._mask_dynamic_array(p_dot),
            source_slice=source_slice,
            metadata=handle.metadata,
        )

    def _permeable_step(
        self,
        handle: StepHandle,
        source_slice: slice,
        label: str,
        p: Array,
        p_dot: Array,
        u: Array,
        u_dot: Array,
        rho: Array | None,
        rho_dot: Array | None,
    ):
        density_given = rho is not None
        if not density_given:
            rho = np.full(p.shape[0], float(self.config.acoustic_parameters.density), dtype=float)
            rho_dot = np.zeros(p.shape[0], dtype=float)
        p, p_dot, u, u_dot, rho, rho_dot = (
            self._mask_dynamic_array(values) for values in (p, p_dot, u, u_dot, rho, rho_dot)
        )
        validate_permeable_step_values(
            label,
            p=p,
            p_dot=p_dot,
            u=u,
            u_dot=u_dot,
            rho=rho if density_given else None,
            rho_dot=rho_dot if density_given else None,
        )
        return SourceStep(
            step_index=handle.step_index,
            write_step=handle.write_step,
            time=handle.time,
            dt=handle.dt,
            p=p,
            p_dot=p_dot,
            source_slice=source_slice,
            metadata=handle.metadata,
            u=u,
            u_dot=u_dot,
            rho=rho,
            rho_dot=rho_dot,
        )


class Hdf5BatchSourceReader(SourceReader):
    """
    A class to read the source data from an HDF5 file.

    The static group holds the points, normals and area of the source points.
    Every step is a group timestep_i with the datasets p and p_dot and the attribute time.
    Steps for the permeable FW-H model also have u, u_dot and the attribute DT.
    """

    def __init__(self, config: AconekoConfig, comm=None):
        super().__init__(config, comm=comm)
        if config.source.hdf5 is None:
            raise ValueError("Hdf5BatchSourceReader requires source.hdf5 config.")
        self.hdf5_config = config.source.hdf5
        self.source_file = Path(self.hdf5_config.source_file)
        self.file: h5py.File | None = None
        self._available_step_indices: list[int] | None = None
        self._step_indices: list[int] | None = None
        self._requested_step_indices: list[int] | None = None
        self._output_step_indices: list[int] | None = None
        self._time_complete: tuple[float, float] | None = None
        self._pressure_reference: float = 0.0

    def open(self):
        if not self.source_file.exists():
            raise FileNotFoundError(f"Source HDF5 file not found: {self.source_file}")
        self.file = h5py.File(self.source_file, "r")
        validate_static_layout(self.file, self.source_file)
        self._pressure_reference = self._resolve_pressure_reference()
        if self.permeable:
            validate_permeable_static_values(self.file)
        self._available_step_indices = available_steps(self.file, self.source_file)
        self._requested_step_indices = self._select_requested_step_indices()
        self._output_step_indices = list(self._requested_step_indices)
        self._step_indices = list(self._requested_step_indices)
        self._time_complete = None

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None

    def get_global_source_size(self):
        file = self._require_file()
        return int(file["static/points"].shape[0])

    def read_static_geometry(self, layout: SourceLayout):
        file = self._require_file()
        source_slice = layout.local_slice

        points = np.asarray(file["static/points"][source_slice], dtype=float)
        normals = np.asarray(file["static/normals"][source_slice], dtype=float)
        area = np.asarray(file["static/area"][source_slice], dtype=float)

        _validate_static_arrays(points, normals, area, "HDF5 static source slice")
        surface_set = read_hdf5_surface_set(file["static"]) if self.permeable else None
        surface_ids = None if surface_set is None else surface_ids_for_layout(surface_set, layout)
        mask = self._apply_source_region(points)
        self._local_region_mask = mask

        return SourceGeometry(
            points=points[mask],
            normals=normals[mask],
            area=area[mask],
            global_size=layout.global_size,
            source_slice=source_slice,
            surface_set=surface_set,
            surface_ids=None if surface_ids is None else surface_ids[mask],
        )

    def iter_step_handles(self):
        for handle in self._handles_for_steps(self._require_step_indices()):
            yield handle

    def read_step(self, handle: StepHandle, layout: SourceLayout):
        file = self._require_file()
        group_name = f"timestep_{handle.step_index}"
        if group_name not in file:
            raise KeyError(f"Missing HDF5 group: {group_name}")

        group = file[group_name]
        _validate_dynamic_layout(group, group_name)

        source_slice = layout.local_slice
        p = np.asarray(group["p"][source_slice], dtype=float)
        p_dot = np.asarray(group["p_dot"][source_slice], dtype=float)
        # Subtract pressure_reference from p
        if self._pressure_reference != 0.0:
            p = p - self._pressure_reference
        if not self.permeable:
            return self._wall_step(handle, source_slice, group_name, p, p_dot)

        u = np.asarray(group["u"][source_slice], dtype=float)
        u_dot = np.asarray(group["u_dot"][source_slice], dtype=float)
        rho = rho_dot = None
        if "rho" in group:
            rho = np.asarray(group["rho"][source_slice], dtype=float)
            rho_dot = np.asarray(group["rho_dot"][source_slice], dtype=float)
        return self._permeable_step(handle, source_slice, group_name, p, p_dot, u, u_dot, rho, rho_dot)

    def configure_observer_time_window(self, bounds):
        """
        Selects the source steps that the requested output times need and sets the complete observer-time range.
        The output times are the requested source times, from the second on, shifted by the middle of the delay range minus half a timestep.

        Parameters
        ----------
        bounds : PropagationBounds
            Minimum and maximum delay between the source points and the receivers.
        """

        file = self._require_file()
        available = self._require_available_step_indices()
        requested = self._require_requested_step_indices()
        aligned = requested_steps(
            available, self.hdf5_config.start_step, available[-1], self.hdf5_config.stride, self.source_file
        )
        if not self.permeable:
            validate_curle_steps(file, aligned, source_file=self.source_file, require_fixed_dt=True)
        if len(aligned) < 2:
            raise ValueError("At least two aligned valid source timesteps are required.")

        requested_times = np.array([self._time_for_step(step) for step in requested], dtype=float)
        if requested_times.size < 2:
            raise ValueError("At least two requested timesteps are required for observer-time output.")
        dt_values = np.diff(requested_times)
        dt = float(np.mean(dt_values))
        if dt <= 0.0 or not np.allclose(dt_values, dt, rtol=1.0e-8, atol=1.0e-12):
            raise ValueError("Requested HDF5 timesteps are not sampled equidistantly in time. Enable time_interpolation")

        shift = 0.5 * (float(bounds.t_max_delay) + float(bounds.t_min_delay) - dt)
        output_times = requested_times[1:] + shift
        output_start = float(output_times[0])
        output_end = float(output_times[-1])

        # Source times needed for the first and the last output time
        needed_source_start = output_start - float(bounds.t_max_delay)
        needed_source_end = output_end - float(bounds.t_min_delay)

        aligned_times = np.array([self._time_for_step(step) for step in aligned], dtype=float)
        start_pos = int(np.searchsorted(aligned_times, needed_source_start, side="right") - 1)
        end_pos = int(np.searchsorted(aligned_times, needed_source_end, side="left"))

        start_pos = max(0, start_pos)
        end_pos = min(len(aligned) - 1, end_pos)
        if end_pos <= start_pos:
            end_pos = min(len(aligned) - 1, start_pos + 1)

        self._step_indices = list(aligned[start_pos:end_pos + 1])
        self._output_step_indices = list(requested)
        if self.permeable:
            validate_permeable_steps(file, self._step_indices)

        read_start_time = float(aligned_times[start_pos])
        read_end_time = float(aligned_times[end_pos])
        receiver_min = bounds.receiver_min_delay
        receiver_max = bounds.receiver_max_delay
        # Complete range of each receiver, nan where it has none
        if receiver_min is not None and receiver_max is not None:
            receiver_min = np.asarray(receiver_min, dtype=float)
            receiver_max = np.asarray(receiver_max, dtype=float)
            complete_start = np.maximum(float(output_start), read_start_time + receiver_max)
            complete_end = np.minimum(float(output_end), read_end_time + receiver_min)
            self._time_complete = np.column_stack((complete_start, complete_end))
            invalid = self._time_complete[:, 0] > self._time_complete[:, 1]
            self._time_complete[invalid, :] = np.nan
            finite_rows = np.isfinite(self._time_complete).all(axis=1)
            has_complete_range = bool(np.any(finite_rows))
            if has_complete_range:
                common_start = float(np.nanmax(self._time_complete[:, 0]))
                common_end = float(np.nanmin(self._time_complete[:, 1]))
            else:
                common_start = float("nan")
                common_end = float("nan")
        else:
            complete_start = read_start_time + float(bounds.t_max_delay)
            complete_end = read_end_time + float(bounds.t_min_delay)
            output_complete_start = max(output_start, complete_start)
            output_complete_end = min(output_end, complete_end)
            has_complete_range = output_complete_start <= output_complete_end
            if has_complete_range:
                self._time_complete = (float(output_complete_start), float(output_complete_end))
                common_start = float(output_complete_start)
                common_end = float(output_complete_end)
            else:
                self._time_complete = (float("nan"), float("nan"))
                common_start = float("nan")
                common_end = float("nan")

        if self._should_print():
            if has_complete_range:
                complete_text = f"[{common_start:.6e}, {common_end:.6e}]"
            else:
                complete_text = "[nan, nan]"
            print(
                "[aconeko] complete observer-time range "
                f"time_complete={complete_text} "
                f"for requested output range [{output_start:.6e}, {output_end:.6e}]."
            )
            # Warn if no output time is complete at all receivers
            if not has_complete_range or common_start > common_end:
                spread = float(bounds.t_max_delay) - float(bounds.t_min_delay)
                print(f"[aconeko] warning: time_complete is empty, the source record must be longer than {spread:.3e} s.")

    def output_step_handles(self):
        """
        Returns the handles of the requested steps, which set the output times.
        """

        steps = self._output_step_indices if self._output_step_indices is not None else self._require_step_indices()
        return self._handles_for_steps(steps)

    def time_complete(self):
        """
        Returns the observer-time range in which the signal of each receiver has the contributions of all source points.
        """

        return self._time_complete

    def _resolve_pressure_reference(self) -> float:
        """
        Returns the reference pressure that read_step subtracts from p.
        It is the attribute pressure_reference of / or /static, or 0 with a warning.
        """

        file = self._require_file()
        for holder, label in ((file, "/"), (file.get("static"), "/static")):
            if holder is None or "pressure_reference" not in holder.attrs:
                continue
            raw = holder.attrs["pressure_reference"]
            value = finite_scalar_attribute(
                raw,
                f"Source file '{self.source_file}' attribute "
                f"'{label}@pressure_reference' must be a finite scalar in Pa, "
                f"got {raw!r}.",
            )
            return float(value)

        if not self._should_print():
            return 0.0
        print(
            f"[aconeko] WARNING: source file '{self.source_file}' declares no "
            "'pressure_reference' attribute, assuming 0 Pa.",
            file=sys.stderr,
        )
        return 0.0

    def _select_requested_step_indices(self):
        available = self._require_available_step_indices()
        start = int(self.hdf5_config.start_step)
        end = self.hdf5_config.end_step
        stride = int(self.hdf5_config.stride)
        if stride < 1:
            raise ValueError("source.hdf5.stride must be >= 1.")

        if end is None:
            end = available[-1]
        selected = requested_steps(available, start, int(end), stride, self.source_file)
        if len(selected) < 2:
            raise ValueError("At least two valid requested source timesteps are required.")
        if self.permeable:
            validate_permeable_steps(self.file, selected)
        else:
            validate_curle_steps(
                self.file,
                selected,
                source_file=self.source_file,
                require_fixed_dt=not self.hdf5_config.time_interpolation.enabled,
            )
        return selected

    def _handles_for_steps(self, steps: list[int]):
        file = self._require_file()
        handles: list[StepHandle] = []
        for output_index, step_index in enumerate(steps, start=1):
            group_name = f"timestep_{step_index}"
            group = file[group_name]
            handles.append(
                StepHandle(
                    step_index=step_index,
                    write_step=output_index,
                    time=float(group.attrs["time"]),
                    dt=float(group.attrs.get("DT", np.nan)),
                    metadata={"group_name": group_name},
                )
            )
        return handles

    def _time_for_step(self, step: int):
        file = self._require_file()
        return float(file[f"timestep_{int(step)}"].attrs["time"])

    def _require_file(self):
        if self.file is None:
            raise RuntimeError("Hdf5BatchSourceReader is not open.")
        return self.file

    def _require_available_step_indices(self):
        if self._available_step_indices is None:
            raise RuntimeError("Hdf5BatchSourceReader has not discovered available timesteps.")
        return self._available_step_indices

    def _require_requested_step_indices(self):
        if self._requested_step_indices is None:
            raise RuntimeError("Hdf5BatchSourceReader has not selected requested timesteps.")
        return self._requested_step_indices

    def _require_step_indices(self):
        if self._step_indices is None:
            raise RuntimeError("Hdf5BatchSourceReader has not selected timesteps.")
        return self._step_indices


class Adios2StreamSourceReader(SourceReader):
    """
    A class to read the source data from an ADIOS2 stream with the SST engine.

    The geometry of the source points comes in the first step as x, y, z, nx, ny, nz and area.
    The steps after it hold p, p_dot and meta.
    Permeable FW-H steps also hold the velocity in u_x, u_y, u_z and u_dot_x, u_dot_y, u_dot_z.
    """

    def __init__(self, config: AconekoConfig, comm=None):
        super().__init__(config, comm=comm)
        if config.source.adios2 is None:
            raise ValueError("Adios2StreamSourceReader requires source.adios2 config.")
        self.adios_config = config.source.adios2
        self.ad = None
        self.io = None
        self.engine = None
        self._global_source_size: int | None = None
        self._static_step_active = False
        self._static_step_consumed = False
        self._active_handle: StepHandle | None = None
        self._density_step_presence: bool | None = None
        self._permeable_variables_validated = False

    def open(self):
        if adios2 is None:
            raise RuntimeError(
                "adios2.bindings is not available. Install ADIOS2 Python bindings "
                "to use source.mode='adios2_stream'."
            )

        use_comm = self.comm is not None and self.comm.Get_size() > 1
        if use_comm and not bool(getattr(adios2, "is_built_with_mpi", False)):
            raise RuntimeError("multi-rank launch requires ADIOS2 Python bindings built with MPI")
        self.ad = adios2.ADIOS(self.comm) if use_comm else adios2.ADIOS()
        self.io = self.ad.DeclareIO(self.adios_config.io_name)
        self.io.SetEngine("SST")

        if self.adios_config.data_transport:
            self.io.SetParameter("DataTransport", str(self.adios_config.data_transport))
        if self.adios_config.open_timeout_secs is not None:
            self.io.SetParameter("OpenTimeoutSecs", str(self.adios_config.open_timeout_secs))

        mode_read = adios2.Mode.Read
        try:
            if use_comm:
                self.engine = self.io.Open(
                    self.adios_config.stream_name, mode_read, self.comm
                )
            else:
                self.engine = self.io.Open(
                    self.adios_config.stream_name, mode_read
                )
        except Exception as exc:
            # Name the open_timeout_secs entry only for a run from a config file
            key = " (source.adios2.open_timeout_secs)" if isinstance(self.config, AconekoConfig) else ""
            raise RuntimeError(
                f"ADIOS2 stream '{self.adios_config.stream_name}' did not open within "
                f"{self.adios_config.open_timeout_secs:g} s{key}: {exc}"
            ) from exc

    def close(self):
        if self.engine is not None:
            try:
                self.engine.Close()
            finally:
                self.engine = None
        self.io = None
        self.ad = None
        self._density_step_presence = None
        self._permeable_variables_validated = False

    def detect_stream_contract(self):
        """
        Finds from the attributes of the stream whether it holds a permeable FW-H or a Curle source.
        """

        self._require_engine()
        if "contract_name" not in self.io.AvailableAttributes():
            return "curle"
        contract_name = self._attribute("contract_name", "string")
        if contract_name != "aconeko.permeable_fwh":
            raise ValueError(
                "Unsupported ADIOS2 attribute 'contract_name': "
                f"'{contract_name}'. Expected 'aconeko.permeable_fwh'."
            )
        return "fwh_permeable"

    def permeable_density_is_explicit(self):

        if not self.permeable:
            return False
        if self._density_step_presence is None:
            raise RuntimeError(
                "Read a permeable dynamic step before querying density presence."
            )
        return bool(self._density_step_presence)

    def get_global_source_size(self):

        self._require_engine()
        if self._global_source_size is not None:
            return self._global_source_size

        status = self.engine.BeginStep()
        if status != adios2.StepStatus.OK:
            raise RuntimeError("ADIOS2 stream ended before static source data was received.")

        self._static_step_active = True
        # Layout of the stream for the model auto
        if self.config.acoustic_analogy.model == "auto":
            self.permeable = self.detect_stream_contract() == "fwh_permeable"
        self._global_source_size = self._get_variable_size("x")
        if self.permeable:
            for name in ("x", "y", "z", "nx", "ny", "nz", "area"):
                self._validate_variable(name, "float64", self._global_source_size)
            self._validate_variable("surface_id", "int32", self._global_source_size)
        return self._global_source_size

    def read_static_geometry(self, layout: SourceLayout | None = None):

        self._require_engine()
        global_size = self.get_global_source_size()

        if layout is None:
            layout = SourceLayout(global_size=global_size, local_start=0, local_count=global_size)

        source_slice = layout.local_slice
        try:
            surface_set = self._read_surface_set(global_size) if self.permeable else None
            points = np.column_stack([self._read_1d(name, source_slice) for name in ("x", "y", "z")])
            normals = np.column_stack([self._read_1d(name, source_slice) for name in ("nx", "ny", "nz")])
            area = self._read_1d("area", source_slice)
            _validate_static_arrays(points, normals, area, "ADIOS2 static source slice")

            surface_ids = None
            if surface_set is not None:
                surface_ids = self._read_1d("surface_id", source_slice, dtype=np.int32)
                self._validate_permeable_static_slice(points, normals, area, surface_ids, layout, surface_set)

            mask = self._apply_source_region(points)
            self._local_region_mask = mask
            self._static_step_consumed = True

            return SourceGeometry(
                points=points[mask],
                normals=normals[mask],
                area=area[mask],
                global_size=global_size,
                source_slice=source_slice,
                surface_set=surface_set,
                surface_ids=None if surface_ids is None else surface_ids[mask],
            )
        finally:
            if self._static_step_active:
                self.engine.EndStep()
                self._static_step_active = False

    def iter_step_handles(self):
        self._require_engine()
        if not self._static_step_consumed:
            raise RuntimeError("Call read_static_geometry() before iterating ADIOS2 dynamic steps.")

        while self.engine.BeginStep() == adios2.StepStatus.OK:
            meta = self._read_full_1d("meta")
            time_value, dt_value, step_index, write_step = _parse_meta(meta)
            # Negative step numbers in meta mark the end of the stream
            if step_index < 0 or write_step < 0:
                if self._should_print():
                    print("[aconeko] received final ADIOS2 stream marker.", flush=True)
                self.engine.EndStep()
                break

            if self.permeable:
                self._density_presence(set(self.io.AvailableVariables()), step_index)
                self._validate_step_variables(self._global_source_size)
                if dt_value <= 0.0:
                    raise RuntimeError(
                        "ADIOS2 permeable FW-H meta sample_dt must be finite and positive."
                    )

            handle = StepHandle(
                step_index=step_index,
                write_step=write_step,
                time=time_value,
                dt=dt_value,
                metadata={"meta": meta},
            )
            self._active_handle = handle
            active_engine = self.engine
            try:
                yield handle
            finally:
                self._active_handle = None
                if active_engine is not None:
                    active_engine.EndStep()

    def read_step(self, handle: StepHandle, layout: SourceLayout):
        if self._active_handle is None or self._active_handle is not handle:
            raise RuntimeError(
                "ADIOS2 read_step() must be called while its StepHandle is active "
                "inside the iter_step_handles() loop."
            )

        source_slice = layout.local_slice
        label = f"ADIOS2 dynamic step {handle.step_index}"
        if self.permeable:
            return self._read_permeable_step(handle, source_slice, label)
        p = self._read_1d("p", source_slice)
        p_dot = self._read_1d("p_dot", source_slice)
        return self._wall_step(handle, source_slice, label, p, p_dot)

    def _read_permeable_step(self, handle: StepHandle, source_slice: slice, label: str):
        available = set(self.io.AvailableVariables())
        for name in _PERMEABLE_STEP_VARIABLES:
            if name not in available:
                raise RuntimeError(
                    f"ADIOS2 variable '{name}' not found in current step."
                )
        p = self._read_1d("p", source_slice)
        p_dot = self._read_1d("p_dot", source_slice)
        u = np.column_stack([self._read_1d(f"u_{axis}", source_slice) for axis in "xyz"])
        u_dot = np.column_stack([self._read_1d(f"u_dot_{axis}", source_slice) for axis in "xyz"])

        has_rho = self._density_presence(available, handle.step_index)
        if self._density_step_presence is None:
            self._density_step_presence = has_rho
        elif has_rho != self._density_step_presence:
            raise ValueError(
                "Permeable density variables are not in every dynamic "
                "ADIOS2 step, presence "
                f"changes at step {handle.step_index}."
            )
        rho = rho_dot = None
        if has_rho:
            rho = self._read_1d("rho", source_slice)
            rho_dot = self._read_1d("rho_dot", source_slice)
        return self._permeable_step(handle, source_slice, label, p, p_dot, u, u_dot, rho, rho_dot)

    def _density_presence(self, available: set[str], step_index: int):
        has_rho = "rho" in available and self._inquire_variable("rho") is not None
        has_rho_dot = "rho_dot" in available and self._inquire_variable("rho_dot") is not None
        if has_rho and not has_rho_dot:
            raise RuntimeError(
                f"ADIOS2 dynamic step {step_index} is missing variable "
                "'rho_dot' required when 'rho' is present."
            )
        if has_rho_dot and not has_rho:
            raise RuntimeError(
                f"ADIOS2 dynamic step {step_index} has variable 'rho_dot' "
                "but no 'rho'. Provide both or neither."
            )
        return has_rho

    def _validate_step_variables(self, global_size: int):
        if self._permeable_variables_validated:
            return

        for name in _PERMEABLE_STEP_VARIABLES:
            self._validate_variable(name, "float64", global_size)
        self._validate_variable("meta", "float64")
        meta_size = self._get_variable_size("meta")
        if meta_size < 4 or meta_size % 4 != 0:
            raise RuntimeError(
                "ADIOS2 variable 'meta' global size must be a positive multiple "
                f"of 4, got {meta_size}."
            )

        has_rho = self._inquire_variable("rho") is not None
        has_rho_dot = self._inquire_variable("rho_dot") is not None
        if has_rho and not has_rho_dot:
            raise RuntimeError(
                "ADIOS2 variable 'rho_dot' not found. It is required when 'rho' is present."
            )
        if has_rho_dot and not has_rho:
            raise RuntimeError(
                "ADIOS2 variable 'rho' not found. Provide both density variables or neither."
            )
        if has_rho:
            self._validate_variable("rho", "float64", global_size)
            self._validate_variable("rho_dot", "float64", global_size)
        self._permeable_variables_validated = True

    def _validate_variable(self, name: str, dtype: str, size: int | None = None):
        var = self._inquire_variable(name)
        if var is None:
            raise RuntimeError(f"ADIOS2 variable '{name}' not found.")
        actual_dtype = _adios_type(var)
        if actual_dtype != dtype:
            raise RuntimeError(
                f"ADIOS2 variable '{name}' must have dtype {dtype}, "
                f"got {actual_dtype}."
            )
        actual_size = self._get_variable_size(name)
        if size is not None and actual_size != int(size):
            raise RuntimeError(
                f"ADIOS2 variable '{name}' must have global size {int(size)}, "
                f"got {actual_size}."
            )

    def _read_surface_set(self, global_size: int):
        version = self._validate_format_attributes()
        count = self._attribute("surface_count", "int32")
        if not 1 <= count <= 4:
            raise ValueError("ADIOS2 attribute 'surface_count' must be between 1 and 4.")
        surface_ids = self._attribute("surface_ids", "int32", count)
        surface_types = self._attribute("surface_types", "int32", count)
        offsets = self._attribute("surface_offsets", "int64", count + 1)

        for index, type_code in enumerate(surface_types):
            if int(type_code) not in {1, 2}:
                raise ValueError(
                    "ADIOS2 attribute 'surface_types' has unknown type code "
                    f"{int(type_code)} at index {index}, expected 1 or "
                    "2."
                )

        sphere_positions = np.flatnonzero(surface_types == 1)
        if sphere_positions.size > 1:
            raise ValueError("ADIOS2 surface metadata may contain at most one sphere.")
        metadata_by_id: dict[int, SurfaceMetadata] = {}
        if sphere_positions.size == 1:
            sphere = self._read_sphere(int(surface_ids[int(sphere_positions[0])]))
            metadata_by_id[sphere.surface_id] = sphere
        for box in self._read_boxes(surface_ids[surface_types == 2], version):
            metadata_by_id[box.surface_id] = box

        surface_set = SurfaceSet(
            surfaces=tuple(metadata_by_id[int(surface_id)] for surface_id in surface_ids),
            surface_offsets=tuple(int(value) for value in offsets),
        )
        if surface_set.global_size != int(global_size):
            raise ValueError(
                "ADIOS2 concatenated source size must equal SurfaceSet.global_size, "
                f"got source size {int(global_size)} and surface size "
                f"{surface_set.global_size}."
            )
        return surface_set

    def _validate_format_attributes(self):
        name = self._attribute("contract_name", "string")
        if name != "aconeko.permeable_fwh":
            raise ValueError(
                "ADIOS2 attribute 'contract_name' must be "
                f"'aconeko.permeable_fwh', got '{name}'."
            )
        version = self._attribute("contract_version", "string")
        try:
            major = int(version.split(".", 1)[0])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ADIOS2 attribute 'contract_version' must be a dotted version "
                f"with major version 1, got '{version}'."
            ) from exc
        if major != 1:
            raise ValueError(
                "ADIOS2 attribute 'contract_version' must have major version 1, "
                f"got '{version}'."
            )

        for key, expected in (
            ("contract_real_type", "float64"),
            ("index_order", "surface_id_ascending/surface_specific_v1"),
        ):
            actual = self._attribute(key, "string")
            if actual != expected:
                raise ValueError(
                    f"ADIOS2 attribute '{key}' must be '{expected}', got '{actual}'."
                )

        density_policy = self._attribute("density_policy", "string")
        if density_policy not in {"incompressible_unit", "compressible_actual"}:
            raise ValueError(
                "ADIOS2 attribute 'density_policy' must be one of "
                "['compressible_actual', 'incompressible_unit'], "
                f"got '{density_policy}'."
            )
        if not np.isfinite(self._attribute("pressure_reference", "float64")):
            raise ValueError(
                "ADIOS2 attribute 'pressure_reference' must be finite."
            )
        return version

    def _read_sphere(self, expected_id: int):
        sphere_id = self._attribute("sphere_surface_id", "int32")
        if sphere_id != expected_id:
            raise ValueError(
                "ADIOS2 attribute 'sphere_surface_id' must match the sphere entry "
                f"in 'surface_ids', expected {expected_id}, got {sphere_id}."
            )
        center = self._attribute("sphere_center", "float64", 3)
        return SurfaceMetadata(
            surface_id=sphere_id,
            surface_type="sphere",
            center=tuple(float(value) for value in center),
            radius=self._attribute("sphere_radius", "float64"),
            n_points=self._attribute("sphere_n_points", "int32"),
        )

    def _read_boxes(self, expected_ids: Array, version: str):
        box_count = self._attribute("box_count", "int32")
        if box_count != int(expected_ids.size):
            raise ValueError(
                "ADIOS2 attribute 'box_count' must match the box entries "
                f"in 'surface_types', expected {int(expected_ids.size)}, got {box_count}."
            )
        if not 0 <= box_count <= 3:
            raise ValueError("ADIOS2 attribute 'box_count' must be between 0 and 3.")
        quadrature = self._attribute("box_quadrature", "string")
        if quadrature != "cell_centered_midpoint":
            raise ValueError(
                "ADIOS2 attribute 'box_quadrature' must be "
                f"'cell_centered_midpoint', got '{quadrature}'."
            )
        has_open_faces = bool(self.io.InquireAttribute("box_open_faces"))
        if box_count == 0 and has_open_faces:
            raise ValueError(
                "ADIOS2 attribute 'box_open_faces' is invalid when box_count is zero."
            )
        if box_count == 0:
            return []

        box_ids = self._attribute("box_surface_ids", "int32", box_count)
        if not np.array_equal(box_ids, expected_ids):
            raise ValueError(
                "ADIOS2 attribute 'box_surface_ids' must match box entries in "
                "'surface_ids'."
            )
        min_corners = self._attribute("box_min_corners", "float64", 3 * box_count).reshape((box_count, 3))
        max_corners = self._attribute("box_max_corners", "float64", 3 * box_count).reshape((box_count, 3))
        resolutions = self._attribute("box_resolutions", "int32", 3 * box_count).reshape((box_count, 3))
        if has_open_faces:
            open_face_masks = self._read_open_face_masks(box_count, version)
        else:
            open_face_masks = np.zeros(box_count, dtype=np.int64)
        return [
            SurfaceMetadata(
                surface_id=int(surface_id),
                surface_type="box",
                min_corner=tuple(float(value) for value in min_corners[index]),
                max_corner=tuple(float(value) for value in max_corners[index]),
                n_cells=tuple(int(value) for value in resolutions[index]),
                open_faces=tuple(
                    face
                    for bit, face in enumerate(_BOX_FACES)
                    if int(open_face_masks[index]) & (1 << bit)
                ),
            )
            for index, surface_id in enumerate(box_ids)
        ]

    def _read_open_face_masks(self, box_count: int, version: str):
        version_parts = version.split(".")
        try:
            minor = int(version_parts[1]) if len(version_parts) > 1 else 0
        except ValueError as exc:
            raise ValueError(
                "ADIOS2 attribute 'box_open_faces' requires contract_version "
                f"1.1 or newer, got '{version}'."
            ) from exc
        if minor < 1:
            raise ValueError(
                "ADIOS2 attribute 'box_open_faces' requires contract_version "
                f"1.1 or newer, got '{version}'."
            )
        open_face_masks = self._attribute("box_open_faces", "int32", box_count)
        if not np.any(open_face_masks):
            raise ValueError(
                "ADIOS2 attribute 'box_open_faces' must contain at least "
                "one nonzero face mask."
            )
        for index, mask in enumerate(open_face_masks):
            if int(mask) < 0 or int(mask) & ~0x3F:
                raise ValueError(
                    "ADIOS2 attribute 'box_open_faces' has "
                    f"mask {int(mask)} at index {index} with bits outside 0 to 5"
                    "."
                )
            if int(mask) == 0x3F:
                raise ValueError(
                    "ADIOS2 attribute 'box_open_faces' must keep at least "
                    f"one face for box index {index}."
                )
        return open_face_masks

    def _attribute(self, name: str, dtype: str, size: int | None = None):
        attribute = self.io.InquireAttribute(name)
        if not attribute:
            raise RuntimeError(f"ADIOS2 attribute '{name}' not found.")
        actual_dtype = _adios_type(attribute)
        if actual_dtype != dtype:
            raise RuntimeError(
                f"ADIOS2 attribute '{name}' must have dtype {dtype}, "
                f"got {actual_dtype}."
            )
        if dtype == "string":
            values = np.asarray(attribute.DataString(), dtype=object).reshape(-1)
            if values.size != 1 or not isinstance(values[0], str):
                raise RuntimeError(f"ADIOS2 attribute '{name}' must be a string scalar.")
            return str(values[0])

        values = np.asarray(attribute.Data()).reshape(-1)
        if size is None:
            if values.size != 1:
                raise RuntimeError(f"ADIOS2 attribute '{name}' must be a scalar.")
            return float(values[0]) if dtype == "float64" else int(values[0])
        if values.size != int(size):
            raise RuntimeError(
                f"ADIOS2 attribute '{name}' must contain {int(size)} values, "
                f"got {values.size}."
            )
        return np.asarray(values, dtype=np.float64 if dtype == "float64" else np.int64)

    def _validate_permeable_static_slice(
        self,
        points: Array,
        normals: Array,
        area: Array,
        surface_ids: Array,
        layout: SourceLayout,
        surface_set: SurfaceSet,
    ):
        label = "ADIOS2 permeable static source slice"
        if np.any(area <= 0.0):
            raise ValueError(f"{label}: area must be positive.")
        normal_magnitude = np.linalg.norm(normals, axis=1)
        if not np.allclose(normal_magnitude, 1.0, rtol=1.0e-12, atol=1.0e-12):
            raise ValueError(f"{label}: normals must have unit length within 1e-12.")

        expected_ids = surface_ids_for_layout(surface_set, layout)
        actual_ids = np.asarray(surface_ids, dtype=np.int64)
        mismatches = np.flatnonzero(actual_ids != expected_ids)
        if mismatches.size:
            local_index = int(mismatches[0])
            raise ValueError(
                "ADIOS2 variable 'surface_id' does not match surface_offsets at "
                f"global index {layout.local_start + local_index}: expected "
                f"{int(expected_ids[local_index])}, got {int(actual_ids[local_index])}."
            )

        for surface in surface_set.surfaces:
            local_mask = actual_ids == surface.surface_id
            _validate_surface_geometry(
                surface,
                points[local_mask],
                normals[local_mask],
            )

        local_area_sums = np.array(
            [float(np.sum(area[actual_ids == surface.surface_id])) for surface in surface_set.surfaces],
            dtype=np.float64,
        )
        global_area_sums = self._global_surface_area_sums(local_area_sums, layout, surface_set.global_size)
        if global_area_sums is None:
            return
        for surface, actual_area in zip(surface_set.surfaces, global_area_sums):
            expected_area = _analytic_surface_area(surface)
            if not np.isclose(
                actual_area,
                expected_area,
                rtol=1.0e-12,
                atol=1.0e-12,
            ):
                raise ValueError(
                    f"ADIOS2 surface_id={surface.surface_id} area sum "
                    f"{float(actual_area):.16e} does not match analytic area "
                    f"{expected_area:.16e} within rtol=1e-12 and atol=1e-12."
                )

    def _global_surface_area_sums(self, local_sums: Array, layout: SourceLayout, global_size: int):
        if layout.local_start == 0 and layout.local_count == int(global_size):
            return local_sums
        if self.comm is None or self.config.parallel.decomposition == "receiver":
            return None
        if int(self.comm.Get_size()) <= 1:
            return None
        global_sums = np.zeros_like(local_sums)
        self.comm.Allreduce(local_sums, global_sums)
        return global_sums

    def _require_engine(self):
        if self.engine is None or self.io is None:
            raise RuntimeError("Adios2StreamSourceReader is not open.")
        return self.engine

    def _inquire_variable(self, name: str):
        var = self.io.InquireVariable(name)
        if self.permeable and not var:
            return None
        return var

    def _get_variable_size(self, name: str):
        var = self._inquire_variable(name)
        if var is None:
            raise RuntimeError(f"ADIOS2 variable '{name}' not found.")
        shape = var.Shape()
        if len(shape) != 1:
            raise RuntimeError(f"ADIOS2 variable '{name}' must be 1D, got shape={shape}.")
        return int(shape[0])

    def _read_1d(self, name: str, source_slice: slice, dtype=np.float64):
        var = self._inquire_variable(name)
        if var is None:
            raise RuntimeError(f"ADIOS2 variable '{name}' not found in current step.")

        start = 0 if source_slice.start is None else int(source_slice.start)
        stop = self._get_variable_size(name) if source_slice.stop is None else int(source_slice.stop)
        count = max(0, stop - start)
        arr = np.empty(count, dtype=dtype)
        if count > 0:
            var.SetSelection(([start], [count]))
            self.engine.Get(var, arr, adios2.Mode.Sync)
        return arr

    def _read_full_1d(self, name: str, dtype=np.float64):
        size = self._get_variable_size(name)
        arr = np.empty(size, dtype=dtype)
        if size > 0:
            var = self._inquire_variable(name)
            if var is None:
                raise RuntimeError(f"ADIOS2 variable '{name}' not found in current step.")
            var.SetSelection(([0], [size]))
            self.engine.Get(var, arr, adios2.Mode.Sync)
        return arr


def _adios_type(adios_object):
    name = adios_object.Type()
    return _ADIOS2_TYPE_NAMES.get(name, name)


def _analytic_surface_area(surface: SurfaceMetadata):
    """
    Computes the area of a sphere, or the area of the faces of a box that are not open.
    """
    if surface.surface_type == "sphere":
        return float(4.0 * np.pi * float(surface.radius) ** 2)
    minimum = np.asarray(surface.min_corner, dtype=float)
    maximum = np.asarray(surface.max_corner, dtype=float)
    lengths = maximum - minimum
    face_areas = (
        ("x_min", lengths[1] * lengths[2]),
        ("x_max", lengths[1] * lengths[2]),
        ("y_min", lengths[0] * lengths[2]),
        ("y_max", lengths[0] * lengths[2]),
        ("z_min", lengths[0] * lengths[1]),
        ("z_max", lengths[0] * lengths[1]),
    )
    return float(
        sum(area for face, area in face_areas if face not in surface.open_faces)
    )


def _validate_surface_geometry(surface: SurfaceMetadata, points: Array, normals: Array):
    if points.shape[0] == 0:
        return
    if surface.surface_type == "sphere":
        center = np.asarray(surface.center, dtype=float)
        radius = float(surface.radius)
        radial = points - center[None, :]
        distance = np.linalg.norm(radial, axis=1)
        if not np.allclose(distance, radius, rtol=1.0e-12, atol=1.0e-12):
            raise ValueError(
                f"ADIOS2 sphere surface_id={surface.surface_id} points must lie "
                "on the declared radius within 1e-12."
            )
        expected_normals = radial / distance[:, None]
        if not np.allclose(normals, expected_normals, rtol=1.0e-12, atol=1.0e-12):
            raise ValueError(
                f"ADIOS2 sphere surface_id={surface.surface_id} normals must point "
                "radially outward within 1e-12."
            )
        return

    minimum = np.asarray(surface.min_corner, dtype=float)
    maximum = np.asarray(surface.max_corner, dtype=float)
    inside = np.all(
        (points >= minimum[None, :] - 1.0e-12)
        & (points <= maximum[None, :] + 1.0e-12),
        axis=1,
    )
    on_min = np.isclose(points, minimum[None, :], rtol=0.0, atol=1.0e-12)
    on_max = np.isclose(points, maximum[None, :], rtol=0.0, atol=1.0e-12)
    on_face = on_min | on_max
    if not np.all(inside) or not np.all(np.sum(on_face, axis=1) == 1):
        raise ValueError(
            f"ADIOS2 box surface_id={surface.surface_id} points must lie in "
            "exactly one declared face interior within 1e-12."
        )
    expected_normals = np.zeros_like(normals)
    rows, axes = np.nonzero(on_face)
    face_names = np.asarray(_BOX_FACES, dtype=object).reshape((3, 2))
    sides = np.where(on_min[rows, axes], 0, 1)
    actual_faces = face_names[axes, sides]
    excluded = np.isin(actual_faces, np.asarray(surface.open_faces, dtype=object))
    if np.any(excluded):
        first = int(np.flatnonzero(excluded)[0])
        raise ValueError(
            f"ADIOS2 box surface_id={surface.surface_id} contains a point on "
            f"excluded face '{actual_faces[first]}'."
        )
    expected_normals[rows, axes] = np.where(on_min[rows, axes], -1.0, 1.0)
    if not np.allclose(normals, expected_normals, rtol=0.0, atol=1.0e-12):
        raise ValueError(
            f"ADIOS2 box surface_id={surface.surface_id} normals must match "
            "the declared outward face normals within 1e-12."
        )


def _validate_static_arrays(points: Array, normals: Array, area: Array, label: str):
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{label}: points must have shape (n, 3), got {points.shape}.")
    if normals.shape != points.shape:
        raise ValueError(f"{label}: normals must have same shape as points.")
    if area.ndim != 1 or area.shape[0] != points.shape[0]:
        raise ValueError(f"{label}: area must have shape (n,), got {area.shape}.")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{label}: points contain non-finite values.")
    if not np.all(np.isfinite(normals)):
        raise ValueError(f"{label}: normals contain non-finite values.")
    if not np.all(np.isfinite(area)):
        raise ValueError(f"{label}: area contains non-finite values.")


def _validate_dynamic_layout(group: h5py.Group, group_name: str):
    if "p" not in group:
        raise KeyError(f"{group_name} is missing dataset 'p'.")
    if "p_dot" not in group:
        raise KeyError(f"{group_name} is missing dataset 'p_dot'.")
    if group["p"].shape != group["p_dot"].shape:
        raise ValueError(f"{group_name}: p and p_dot shapes differ.")
    if "time" not in group.attrs:
        raise KeyError(f"{group_name} is missing attribute 'time'.")


def _parse_meta(meta: Array):
    """
    Reads the time, dt, step index and write step from meta.
    """

    if meta.size < 4:
        raise RuntimeError(
            "ADIOS2 variable 'meta' must contain at least "
            f"[time, dt, tstep, write_step], got {meta.size} values."
        )

    if meta.size % 4 != 0:
        raise RuntimeError(f"ADIOS2 variable 'meta' length must be a multiple of 4, got {meta.size}.")

    blocks = np.asarray(meta, dtype=float).reshape((-1, 4))
    first = blocks[0]
    if not np.all(np.isfinite(first)):
        raise RuntimeError("ADIOS2 variable 'meta' contains non-finite values.")

    if blocks.shape[0] > 1 and not np.allclose(blocks, first, rtol=1.0e-12, atol=1.0e-12):
        raise RuntimeError("ADIOS2 variable 'meta' is inconsistent across writer ranks.")

    time_value = float(first[0])
    dt_value = float(first[1])
    step_index = int(round(float(first[2])))
    write_step = int(round(float(first[3])))
    return time_value, dt_value, step_index, write_step
