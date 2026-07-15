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

try: 
    import adios2.bindings as adios2
except Exception:  
    adios2 = None  


Array = np.ndarray

_HDF5_SURFACE_SCHEMA_ATTRIBUTE = "aconeko_surface_schema"
_HDF5_SURFACE_SCHEMA_NAME = "aconeko.permeable_surface_set"
_HDF5_SURFACE_SCHEMA_VERSION = 1


def encode_hdf5_surface_set(surface_set: SurfaceSet) -> str:

    if not isinstance(surface_set, SurfaceSet):
        raise TypeError("surface_set must be a SurfaceSet")
    surfaces: list[dict[str, object]] = []
    for surface in surface_set.surfaces:
        if surface.surface_type == "sphere":
            surfaces.append(
                {
                    "surface_id": surface.surface_id,
                    "surface_type": "sphere",
                    "center": list(surface.center),
                    "radius": surface.radius,
                    "n_points": surface.n_points,
                }
            )
        else:
            surfaces.append(
                {
                    "surface_id": surface.surface_id,
                    "surface_type": "box",
                    "min_corner": list(surface.min_corner),
                    "max_corner": list(surface.max_corner),
                    "n_cells": list(surface.n_cells),
                    "open_faces": list(surface.open_faces),
                }
            )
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
        if surface_type == "sphere":
            expected = {
                "surface_id",
                "surface_type",
                "center",
                "radius",
                "n_points",
            }
            if set(raw) != expected:
                raise ValueError(
                    f"HDF5 sphere surface metadata entry {index} has unknown or "
                    "missing fields."
                )
            surfaces.append(
                SurfaceMetadata(
                    surface_id=raw["surface_id"],
                    surface_type="sphere",
                    center=raw["center"],
                    radius=raw["radius"],
                    n_points=raw["n_points"],
                )
            )
        elif surface_type == "box":
            expected = {
                "surface_id",
                "surface_type",
                "min_corner",
                "max_corner",
                "n_cells",
                "open_faces",
            }
            if set(raw) != expected:
                raise ValueError(
                    f"HDF5 box surface metadata entry {index} has unknown or "
                    "missing fields."
                )
            surfaces.append(
                SurfaceMetadata(
                    surface_id=raw["surface_id"],
                    surface_type="box",
                    min_corner=raw["min_corner"],
                    max_corner=raw["max_corner"],
                    n_cells=raw["n_cells"],
                    open_faces=raw["open_faces"],
                )
            )
        else:
            raise ValueError(
                f"HDF5 permeable surface metadata entry {index} has unsupported "
                f"surface_type '{surface_type}'."
            )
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
        if self.comm is None:
            return True
        try:
            return int(self.comm.Get_rank()) == 0
        except Exception:
            return True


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
        self._permeable_step_metadata: dict[int, tuple[bool, float, float]] = {}
        self._validated_permeable_step_sets: set[tuple[int, ...]] = set()
        self._pressure_reference: float = 0.0

    def open(self):
        if not self.source_file.exists():
            raise FileNotFoundError(f"Source HDF5 file not found: {self.source_file}")
        self.file = h5py.File(self.source_file, "r")
        self._permeable_step_metadata.clear()
        self._validated_permeable_step_sets.clear()
        self._validate_static_layout()
        self._pressure_reference = self._resolve_pressure_reference()
        if self._uses_permeable_contract():
            self._validate_permeable_static_values()
        self._available_step_indices = self._discover_available_step_indices()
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
        surface_set = None
        surface_ids = None
        if self._uses_permeable_contract():
            surface_set = read_hdf5_surface_set(file["static"])
            if surface_set is not None:
                surface_ids = surface_ids_for_layout(surface_set, layout)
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

        if self._uses_permeable_contract():
            u = np.asarray(group["u"][source_slice], dtype=float)
            u_dot = np.asarray(group["u_dot"][source_slice], dtype=float)
            density_from_file = "rho" in group
            if density_from_file:
                rho = np.asarray(group["rho"][source_slice], dtype=float)
                rho_dot = np.asarray(group["rho_dot"][source_slice], dtype=float)
            else:
                local_count = p.shape[0]
                rho = np.full(
                    local_count,
                    float(self.config.acoustic_parameters.density),
                    dtype=float,
                )
                rho_dot = np.zeros(local_count, dtype=float)

            p = self._mask_dynamic_array(p)
            p_dot = self._mask_dynamic_array(p_dot)
            u = self._mask_dynamic_array(u)
            u_dot = self._mask_dynamic_array(u_dot)
            rho = self._mask_dynamic_array(rho)
            rho_dot = self._mask_dynamic_array(rho_dot)
            validate_permeable_step_values(
                group_name,
                p=p,
                p_dot=p_dot,
                u=u,
                u_dot=u_dot,
                rho=rho if density_from_file else None,
                rho_dot=rho_dot if density_from_file else None,
            )
        else:
            u = None
            u_dot = None
            rho = None
            rho_dot = None
            if not _all_finite(p):
                raise ValueError(
                    f"Source file '{self.source_file.resolve()}' dataset "
                    f"'/{group_name}/p' contains non-finite values."
                )
            if not _all_finite(p_dot):
                raise ValueError(
                    f"Source file '{self.source_file.resolve()}' dataset "
                    f"'/{group_name}/p_dot' contains non-finite values."
                )

        return SourceStep(
            step_index=handle.step_index,
            write_step=handle.write_step,
            time=handle.time,
            dt=handle.dt,
            p=p if self._uses_permeable_contract() else self._mask_dynamic_array(p),
            p_dot=p_dot if self._uses_permeable_contract() else self._mask_dynamic_array(p_dot),
            source_slice=source_slice,
            metadata=handle.metadata,
            u=u,
            u_dot=u_dot,
            rho=rho,
            rho_dot=rho_dot,
        )

    def configure_observer_time_window(self, bounds):
        """
        Selects the source steps that the requested output times need and sets the complete observer-time range.
        The output times are the requested source times, from the second on, shifted by the middle of the delay range minus half a timestep.

        Parameters
        ----------
        bounds : PropagationBounds
            Minimum and maximum delay between the source points and the receivers.
        """

        self._require_file()
        available = self._require_available_step_indices()
        requested = self._require_requested_step_indices()
        start = int(self.hdf5_config.start_step)
        stride = int(self.hdf5_config.stride)

        aligned = list(range(start, available[-1] + 1, stride))
        available_set = set(available)
        missing = [step for step in aligned if step not in available_set]
        if missing:
            raise KeyError(
                f"Source file '{self.source_file.resolve()}' is missing requested "
                f"group '/timestep_{missing[0]}'."
            )
        if not self._uses_permeable_contract():
            for step in aligned:
                self._validate_curle_step(step)
            _validate_curle_time_series(
                aligned,
                [self._time_for_step(step) for step in aligned],
                source_file=self.source_file,
                require_fixed_dt=True,
            )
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

        clamped_before = start_pos < 0
        clamped_after = end_pos >= len(aligned)
        start_pos = max(0, start_pos)
        end_pos = min(len(aligned) - 1, end_pos)
        if end_pos <= start_pos:
            end_pos = min(len(aligned) - 1, start_pos + 1)

        self._step_indices = list(aligned[start_pos:end_pos + 1])
        self._output_step_indices = list(requested)
        if self._uses_permeable_contract():
            self._validate_permeable_steps(self._step_indices)

        read_start_time = float(aligned_times[start_pos])
        read_end_time = float(aligned_times[end_pos])
        receiver_min = getattr(bounds, "receiver_min_delay", None)
        receiver_max = getattr(bounds, "receiver_max_delay", None)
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
            if clamped_before or clamped_after or common_start > output_start or common_end < output_end:
                sides = []
                if clamped_before or common_start > output_start:
                    sides.append("before the first available step")
                if clamped_after or common_end < output_end:
                    sides.append("after the last available step")
                side_text = " and ".join(sides) if sides else "at the selected boundary"
                print(
                    "[aconeko] WARNING: requested observer-time window needs source data "
                    f"from t={needed_source_start:.6e} to t={needed_source_end:.6e}, "
                    f"missing {side_text}."
                )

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

    def _validate_static_layout(self):
        file = self._require_file()
        for name in ("static/points", "static/normals", "static/area"):
            if name not in file:
                raise KeyError(f"Source file '{self.source_file}' is missing /{name}.")

        points_shape = file["static/points"].shape
        normals_shape = file["static/normals"].shape
        area_shape = file["static/area"].shape

        if len(points_shape) != 2 or points_shape[1] != 3:
            raise ValueError("/static/points must have shape (n_source, 3).")
        if normals_shape != points_shape:
            raise ValueError("/static/normals must have the same shape as /static/points.")
        if len(area_shape) != 1 or area_shape[0] != points_shape[0]:
            raise ValueError("/static/area must have shape (n_source,).")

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
            value = _finite_scalar_attribute(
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

    def _validate_permeable_static_values(self):
        _validate_permeable_static_values(self._require_file())

    def _discover_available_step_indices(self):
        file = self._require_file()
        available = sorted(
            int(key.split("_", 1)[1])
            for key in file.keys()
            if key.startswith("timestep_") and key.split("_", 1)[1].isdigit()
        )
        if not available:
            raise ValueError(f"Source file '{self.source_file}' contains no timestep_i groups.")
        return available

    def _select_requested_step_indices(self):
        available = self._require_available_step_indices()
        start = int(self.hdf5_config.start_step)
        end = self.hdf5_config.end_step
        stride = int(self.hdf5_config.stride)
        if stride < 1:
            raise ValueError("source.hdf5.stride must be >= 1.")

        if end is None:
            end = available[-1]
        end = int(end)

        available_set = set(available)
        candidates = list(range(start, end + 1, stride))
        missing = [step for step in candidates if step not in available_set]
        if missing:
            group_path = f"/timestep_{missing[0]}"
            raise KeyError(
                f"Source file '{self.source_file.resolve()}' is missing requested "
                f"group '{group_path}'."
            )
        selected = candidates
        if len(selected) < 2:
            raise ValueError("At least two valid requested source timesteps are required.")
        if self._uses_permeable_contract():
            self._validate_permeable_steps(selected)
        else:
            for step in selected:
                self._validate_curle_step(step)
            _validate_curle_time_series(
                selected,
                [self._time_for_step(step) for step in selected],
                source_file=self.source_file,
                require_fixed_dt=not self.hdf5_config.time_interpolation.enabled,
            )
        return selected

    def _validate_permeable_steps(self, steps: list[int]):
        file = self._require_file()
        step_set = tuple(steps)
        if step_set in self._validated_permeable_step_sets:
            return

        density_present: bool | None = None
        times: list[float] = []
        dts: list[float] = []

        for step in steps:
            metadata = self._permeable_step_metadata.get(step)
            if metadata is None:
                group_name = f"timestep_{step}"
                if group_name not in file:
                    raise KeyError(f"Missing HDF5 group: {group_name}")
                metadata = _validate_permeable_dynamic_group(
                    file[group_name],
                    group_name,
                    n_source=int(file["static/points"].shape[0]),
                )
                self._permeable_step_metadata[step] = metadata
            present, time_value, dt_value = metadata
            if density_present is None:
                density_present = present
            elif present != density_present:
                group_name = f"timestep_{step}"
                raise ValueError(
                    "Permeable density datasets are not in every selected "
                    "timestep, presence changes "
                    f"at {group_name}."
                )
            times.append(time_value)
            dts.append(dt_value)

        _validate_permeable_time_series(steps, times, dts)
        self._validated_permeable_step_sets.add(step_set)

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

    def _validate_curle_step(self, step: int):
        file = self._require_file()
        group_name = f"timestep_{int(step)}"
        if group_name not in file:
            raise KeyError(
                f"Source file '{self.source_file.resolve()}' is missing "
                f"/{group_name}."
            )
        _validate_curle_dynamic_group(
            file[group_name],
            group_name,
            n_source=int(file["static/points"].shape[0]),
            source_file=self.source_file,
        )

    def _should_print(self):
        if self.comm is None:
            return True
        try:
            return int(self.comm.Get_rank()) == 0
        except Exception:
            return True

    def _uses_permeable_contract(self):
        return self.config.acoustic_analogy.model == "fwh_permeable"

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
        self._surface_set: SurfaceSet | None = None
        self._density_definition_present: bool | None = None
        self._density_step_presence: bool | None = None
        self._permeable_variables_validated = False
        self._detected_stream_contract: str | None = None

    def open(self):
        if adios2 is None:  
            raise RuntimeError(
                "adios2.bindings is not available. Install ADIOS2 Python bindings "
                "to use source.mode='adios2_stream'."
            )

        self._detected_stream_contract = None

        use_comm = self.comm is not None and self.comm.Get_size() > 1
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
            raise RuntimeError(
                "ADIOS2 stream "
                f"'{self.adios_config.stream_name}' did not open within "
                f"source.adios2.open_timeout_secs="
                f"{self.adios_config.open_timeout_secs:g}: "
                f"{exc}"
            ) from exc

    def close(self):
        if self.engine is not None:
            try:
                self.engine.Close()
            finally:
                self.engine = None
        self.io = None
        self.ad = None
        self._surface_set = None
        self._density_definition_present = None
        self._density_step_presence = None
        self._permeable_variables_validated = False
        self._detected_stream_contract = None

    def detect_stream_contract(self):
        """
        Finds from the attributes of the stream whether it holds a permeable FW-H or a Curle source.
        """

        self._require_engine()
        if self._detected_stream_contract is not None:
            return self._detected_stream_contract

        available_attributes = getattr(self.io, "AvailableAttributes", None)
        if callable(available_attributes):
            try:
                available = available_attributes()
            except Exception:
                available = None
            if available is not None and "contract_name" not in available:
                self._detected_stream_contract = "curle"
                return self._detected_stream_contract

        inquire = getattr(self.io, "InquireAttribute", None)
        attribute = None if inquire is None else inquire("contract_name")
        if attribute is None:
            self._detected_stream_contract = "curle"
            return self._detected_stream_contract
        try:
            if not bool(attribute):
                self._detected_stream_contract = "curle"
                return self._detected_stream_contract
        except Exception:
            pass

        contract_name = self._read_string_attribute("contract_name")
        if contract_name != "aconeko.permeable_fwh":
            raise ValueError(
                "Unsupported ADIOS2 attribute 'contract_name': "
                f"'{contract_name}'. Expected 'aconeko.permeable_fwh'."
            )
        self._detected_stream_contract = "fwh_permeable"
        return self._detected_stream_contract

    def permeable_density_is_explicit(self):

        if self.detect_stream_contract() != "fwh_permeable":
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
        self._global_source_size = self._get_variable_size("x")
        if self._uses_permeable_contract():
            self._validate_permeable_static_variable_definitions(self._global_source_size)
        return self._global_source_size

    def read_static_geometry(self, layout: SourceLayout | None = None):

        self._require_engine()
        global_size = self.get_global_source_size()

        if layout is None:
            layout = SourceLayout(global_size=global_size, local_start=0, local_count=global_size)

        source_slice = layout.local_slice
        try:
            surface_set = None
            surface_ids = None
            if self._uses_permeable_contract():
                surface_set = self._read_permeable_surface_set(global_size)

            x = self._read_1d("x", source_slice)
            y = self._read_1d("y", source_slice)
            z = self._read_1d("z", source_slice)
            nx = self._read_1d("nx", source_slice)
            ny = self._read_1d("ny", source_slice)
            nz = self._read_1d("nz", source_slice)
            area = self._read_1d("area", source_slice)

            points = np.column_stack((x, y, z))
            normals = np.column_stack((nx, ny, nz))
            _validate_static_arrays(points, normals, area, "ADIOS2 static source slice")

            if surface_set is not None:
                surface_ids = self._read_1d("surface_id", source_slice, dtype=np.int32)
                self._validate_permeable_static_slice(
                    points=points,
                    normals=normals,
                    area=area,
                    surface_ids=surface_ids,
                    layout=layout,
                    surface_set=surface_set,
                )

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

        while True:
            status = self.engine.BeginStep()
            if status != adios2.StepStatus.OK:
                break

            meta = self._read_full_1d("meta")
            time_value, dt_value, step_index, write_step = _parse_meta(meta)
            # Negative step numbers in meta mark the end of the stream
            if step_index < 0 or write_step < 0:
                if self._should_print():
                    print("[aconeko] received final ADIOS2 stream marker.", flush=True)
                self.engine.EndStep()
                break

            if self._uses_permeable_contract():
                available = self._available_variable_names()
                if available is not None:
                    has_rho, has_rho_dot = self._permeable_density_presence(available)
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
                self._validate_permeable_variable_definitions(self._global_source_size)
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
        available = None
        if self._uses_permeable_contract():
            required = (
                "p",
                "p_dot",
                "u_x",
                "u_y",
                "u_z",
                "u_dot_x",
                "u_dot_y",
                "u_dot_z",
            )
            available = self._available_variable_names()
            if available is not None:
                for name in required:
                    if name not in available:
                        raise RuntimeError(
                            f"ADIOS2 variable '{name}' not found in current step."
                        )

        p = self._read_1d("p", source_slice)
        p_dot = self._read_1d("p_dot", source_slice)

        if self._uses_permeable_contract():
            u = np.column_stack(
                (
                    self._read_1d("u_x", source_slice),
                    self._read_1d("u_y", source_slice),
                    self._read_1d("u_z", source_slice),
                )
            )
            u_dot = np.column_stack(
                (
                    self._read_1d("u_dot_x", source_slice),
                    self._read_1d("u_dot_y", source_slice),
                    self._read_1d("u_dot_z", source_slice),
                )
            )

            if available is None:
                has_rho = bool(self._density_definition_present)
                has_rho_dot = has_rho
            else:
                has_rho, has_rho_dot = self._permeable_density_presence(available)
            if has_rho and not has_rho_dot:
                raise RuntimeError(
                    f"ADIOS2 dynamic step {handle.step_index} is missing variable "
                    "'rho_dot' required when 'rho' is present."
                )
            if has_rho_dot and not has_rho:
                raise RuntimeError(
                    f"ADIOS2 dynamic step {handle.step_index} has variable 'rho_dot' "
                    "but no 'rho'. Provide both or neither."
                )

            density_from_stream = has_rho
            if self._density_step_presence is None:
                self._density_step_presence = density_from_stream
            elif density_from_stream != self._density_step_presence:
                raise ValueError(
                    "Permeable density variables are not in every dynamic "
                    "ADIOS2 step, presence "
                    f"changes at step {handle.step_index}."
                )

            if density_from_stream:
                rho = self._read_1d("rho", source_slice)
                rho_dot = self._read_1d("rho_dot", source_slice)
            else:
                rho = np.full(
                    p.shape[0],
                    float(self.config.acoustic_parameters.density),
                    dtype=float,
                )
                rho_dot = np.zeros(p.shape[0], dtype=float)

            p = self._mask_dynamic_array(p)
            p_dot = self._mask_dynamic_array(p_dot)
            u = self._mask_dynamic_array(u)
            u_dot = self._mask_dynamic_array(u_dot)
            rho = self._mask_dynamic_array(rho)
            rho_dot = self._mask_dynamic_array(rho_dot)
            validate_permeable_step_values(
                f"ADIOS2 dynamic step {handle.step_index}",
                p=p,
                p_dot=p_dot,
                u=u,
                u_dot=u_dot,
                rho=rho if density_from_stream else None,
                rho_dot=rho_dot if density_from_stream else None,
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

    def _uses_permeable_contract(self):
        model = self.config.acoustic_analogy.model
        if model == "auto":
            return self.detect_stream_contract() == "fwh_permeable"
        return model == "fwh_permeable"

    def _permeable_density_presence(self, available: set[str]):
        has_rho = "rho" in available and self._inquire_variable("rho") is not None
        has_rho_dot = (
            "rho_dot" in available and self._inquire_variable("rho_dot") is not None
        )
        return has_rho, has_rho_dot

    def _validate_permeable_static_variable_definitions(self, global_size: int):
        for name in ("x", "y", "z", "nx", "ny", "nz", "area"):
            self._validate_variable_definition(
                name,
                expected_dtype="float64",
                expected_size=global_size,
            )
        self._validate_variable_definition(
            "surface_id",
            expected_dtype="int32",
            expected_size=global_size,
        )

    def _validate_permeable_variable_definitions(self, global_size: int):
        if self._permeable_variables_validated:
            return

        float_variables = (
            "p",
            "p_dot",
            "u_x",
            "u_y",
            "u_z",
            "u_dot_x",
            "u_dot_y",
            "u_dot_z",
        )
        for name in float_variables:
            self._validate_variable_definition(
                name,
                expected_dtype="float64",
                expected_size=global_size,
            )
        self._validate_variable_definition("meta", expected_dtype="float64")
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
            self._validate_variable_definition(
                "rho", expected_dtype="float64", expected_size=global_size
            )
            self._validate_variable_definition(
                "rho_dot", expected_dtype="float64", expected_size=global_size
            )
        self._density_definition_present = has_rho
        self._permeable_variables_validated = True

    def _validate_variable_definition(
        self,
        name: str,
        *,
        expected_dtype: str,
        expected_size: int | None = None,
    ):
        var = self._inquire_variable(name)
        if var is None:
            raise RuntimeError(f"ADIOS2 variable '{name}' not found.")
        actual_dtype = _adios_object_dtype(var)
        if actual_dtype != expected_dtype:
            raise RuntimeError(
                f"ADIOS2 variable '{name}' must have dtype {expected_dtype}, "
                f"got {actual_dtype}."
            )
        actual_size = self._get_variable_size(name)
        if expected_size is not None and actual_size != int(expected_size):
            raise RuntimeError(
                f"ADIOS2 variable '{name}' must have global size {int(expected_size)}, "
                f"got {actual_size}."
            )

    def _read_permeable_surface_set(self, global_size: int):
        if self._surface_set is not None:
            return self._surface_set

        contract_name = self._read_string_attribute("contract_name")
        if contract_name != "aconeko.permeable_fwh":
            raise ValueError(
                "ADIOS2 attribute 'contract_name' must be "
                f"'aconeko.permeable_fwh', got '{contract_name}'."
            )
        contract_version = self._read_string_attribute("contract_version")
        try:
            contract_major = int(contract_version.split(".", 1)[0])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ADIOS2 attribute 'contract_version' must be a dotted version "
                f"with major version 1, got '{contract_version}'."
            ) from exc
        if contract_major != 1:
            raise ValueError(
                "ADIOS2 permeable FW-H contract major version must be 1, "
                f"got '{contract_version}'."
            )

        expected_strings = {
            "contract_real_type": "float64",
            "index_order": "surface_id_ascending/surface_specific_v1",
        }
        for name, expected in expected_strings.items():
            actual = self._read_string_attribute(name)
            if actual != expected:
                raise ValueError(
                    f"ADIOS2 attribute '{name}' must be '{expected}', got '{actual}'."
                )

        density_policy = self._read_string_attribute("density_policy")
        if density_policy not in {"incompressible_unit", "compressible_actual"}:
            raise ValueError(
                "ADIOS2 attribute 'density_policy' must be one of "
                "['compressible_actual', 'incompressible_unit'], "
                f"got '{density_policy}'."
            )
        pressure_reference = self._read_attribute_scalar(
            "pressure_reference", expected_dtype="float64", cast=float
        )
        if not np.isfinite(pressure_reference):
            raise ValueError(
                "ADIOS2 attribute 'pressure_reference' must be finite."
            )

        surface_count = self._read_attribute_scalar(
            "surface_count", expected_dtype="int32", cast=int
        )
        if not 1 <= surface_count <= 4:
            raise ValueError("ADIOS2 attribute 'surface_count' must be between 1 and 4.")
        surface_ids = self._read_attribute_array(
            "surface_ids", expected_dtype="int32", size=surface_count, cast=np.int64
        )
        surface_types = self._read_attribute_array(
            "surface_types", expected_dtype="int32", size=surface_count, cast=np.int64
        )
        offsets = self._read_attribute_array(
            "surface_offsets", expected_dtype="int64", size=surface_count + 1, cast=np.int64
        )

        for index, type_code in enumerate(surface_types):
            if int(type_code) not in {1, 2}:
                raise ValueError(
                    "ADIOS2 attribute 'surface_types' has unknown type code "
                    f"{int(type_code)} at index {index}, expected 1 or "
                    "2."
                )

        sphere_positions = np.flatnonzero(surface_types == 1)
        box_positions = np.flatnonzero(surface_types == 2)
        if sphere_positions.size > 1:
            raise ValueError("ADIOS2 surface metadata may contain at most one sphere.")

        metadata_by_id: dict[int, SurfaceMetadata] = {}
        if sphere_positions.size == 1:
            sphere_position = int(sphere_positions[0])
            sphere_id = self._read_attribute_scalar(
                "sphere_surface_id", expected_dtype="int32", cast=int
            )
            expected_sphere_id = int(surface_ids[sphere_position])
            if sphere_id != expected_sphere_id:
                raise ValueError(
                    "ADIOS2 attribute 'sphere_surface_id' must match the sphere entry "
                    f"in 'surface_ids', expected {expected_sphere_id}, got {sphere_id}."
                )
            center = self._read_attribute_array(
                "sphere_center", expected_dtype="float64", size=3, cast=np.float64
            )
            radius = self._read_attribute_scalar(
                "sphere_radius", expected_dtype="float64", cast=float
            )
            n_points = self._read_attribute_scalar(
                "sphere_n_points", expected_dtype="int32", cast=int
            )
            metadata_by_id[sphere_id] = SurfaceMetadata(
                surface_id=sphere_id,
                surface_type="sphere",
                center=tuple(float(value) for value in center),
                radius=radius,
                n_points=n_points,
            )

        box_count = self._read_attribute_scalar(
            "box_count", expected_dtype="int32", cast=int
        )
        if box_count != int(box_positions.size):
            raise ValueError(
                "ADIOS2 attribute 'box_count' must match the box entries "
                f"in 'surface_types', expected {int(box_positions.size)}, got {box_count}."
            )
        if not 0 <= box_count <= 3:
            raise ValueError("ADIOS2 attribute 'box_count' must be between 0 and 3.")
        quadrature = self._read_string_attribute("box_quadrature")
        if quadrature != "cell_centered_midpoint":
            raise ValueError(
                "ADIOS2 attribute 'box_quadrature' must be "
                f"'cell_centered_midpoint', got '{quadrature}'."
            )
        open_faces_attribute = self._inquire_optional_attribute("box_open_faces")
        if box_count == 0 and open_faces_attribute is not None:
            raise ValueError(
                "ADIOS2 attribute 'box_open_faces' is invalid when box_count is zero."
            )
        if box_count:
            box_ids = self._read_attribute_array(
                "box_surface_ids", expected_dtype="int32", size=box_count, cast=np.int64
            )
            expected_box_ids = surface_ids[box_positions]
            if not np.array_equal(box_ids, expected_box_ids):
                raise ValueError(
                    "ADIOS2 attribute 'box_surface_ids' must match box entries in "
                    "'surface_ids'."
                )
            min_corners = self._read_attribute_array(
                "box_min_corners",
                expected_dtype="float64",
                size=3 * box_count,
                cast=np.float64,
            ).reshape((box_count, 3))
            max_corners = self._read_attribute_array(
                "box_max_corners",
                expected_dtype="float64",
                size=3 * box_count,
                cast=np.float64,
            ).reshape((box_count, 3))
            resolutions = self._read_attribute_array(
                "box_resolutions",
                expected_dtype="int32",
                size=3 * box_count,
                cast=np.int64,
            ).reshape((box_count, 3))
            open_face_masks = np.zeros(box_count, dtype=np.int64)
            if open_faces_attribute is not None:
                version_parts = contract_version.split(".")
                try:
                    contract_minor = int(version_parts[1]) if len(version_parts) > 1 else 0
                except ValueError as exc:
                    raise ValueError(
                        "ADIOS2 attribute 'box_open_faces' requires contract_version "
                        f"1.1 or newer, got '{contract_version}'."
                    ) from exc
                if contract_minor < 1:
                    raise ValueError(
                        "ADIOS2 attribute 'box_open_faces' requires contract_version "
                        f"1.1 or newer, got '{contract_version}'."
                    )
                open_face_masks = self._read_attribute_array(
                    "box_open_faces",
                    expected_dtype="int32",
                    size=box_count,
                    cast=np.int64,
                )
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
            face_names = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
            for index, surface_id in enumerate(box_ids):
                sid = int(surface_id)
                metadata_by_id[sid] = SurfaceMetadata(
                    surface_id=sid,
                    surface_type="box",
                    min_corner=tuple(float(value) for value in min_corners[index]),
                    max_corner=tuple(float(value) for value in max_corners[index]),
                    n_cells=tuple(int(value) for value in resolutions[index]),
                    open_faces=tuple(
                        face
                        for bit, face in enumerate(face_names)
                        if int(open_face_masks[index]) & (1 << bit)
                    ),
                )

        surfaces = tuple(metadata_by_id[int(surface_id)] for surface_id in surface_ids)
        surface_set = SurfaceSet(
            surfaces=surfaces,
            surface_offsets=tuple(int(value) for value in offsets),
        )
        if surface_set.global_size != int(global_size):
            raise ValueError(
                "ADIOS2 concatenated source size must equal SurfaceSet.global_size, "
                f"got source size {int(global_size)} and surface size "
                f"{surface_set.global_size}."
            )
        self._surface_set = surface_set
        return surface_set

    def _read_string_attribute(self, name: str):
        attribute = self._inquire_attribute(name)
        actual_dtype = _adios_object_dtype(attribute)
        if actual_dtype != "string":
            raise RuntimeError(
                f"ADIOS2 attribute '{name}' must have dtype string, got {actual_dtype}."
            )
        values = _adios_attribute_values(attribute)
        if isinstance(values, str):
            return values
        flattened = np.asarray(values, dtype=object).reshape(-1)
        if flattened.size != 1 or not isinstance(flattened[0], str):
            raise RuntimeError(f"ADIOS2 attribute '{name}' must be a string scalar.")
        return str(flattened[0])

    def _read_attribute_scalar(self, name: str, *, expected_dtype: str, cast):
        values = self._read_attribute_values(name, expected_dtype=expected_dtype)
        flattened = np.asarray(values).reshape(-1)
        if flattened.size != 1:
            raise RuntimeError(f"ADIOS2 attribute '{name}' must be a scalar.")
        return cast(flattened[0])

    def _read_attribute_array(
        self,
        name: str,
        *,
        expected_dtype: str,
        size: int,
        cast,
    ):
        values = self._read_attribute_values(name, expected_dtype=expected_dtype)
        flattened = np.asarray(values).reshape(-1)
        if flattened.size != int(size):
            raise RuntimeError(
                f"ADIOS2 attribute '{name}' must contain {int(size)} values, "
                f"got {flattened.size}."
            )
        return np.asarray(flattened, dtype=cast)

    def _read_attribute_values(self, name: str, *, expected_dtype: str):
        attribute = self._inquire_attribute(name)
        actual_dtype = _adios_object_dtype(attribute)
        if actual_dtype != expected_dtype:
            raise RuntimeError(
                f"ADIOS2 attribute '{name}' must have dtype {expected_dtype}, "
                f"got {actual_dtype}."
            )
        return _adios_attribute_values(attribute)

    def _inquire_attribute(self, name: str):
        attribute = self._inquire_optional_attribute(name)
        if attribute is None:
            raise RuntimeError(f"ADIOS2 attribute '{name}' not found.")
        return attribute

    def _inquire_optional_attribute(self, name: str):
        inquire = getattr(self.io, "InquireAttribute", None)
        attribute = None if inquire is None else inquire(name)
        if attribute is None:
            return None
        try:
            return attribute if bool(attribute) else None
        except Exception:
            return None

    def _validate_permeable_static_slice(
        self,
        *,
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

        global_indices = np.arange(layout.local_start, layout.local_stop, dtype=np.int64)
        offsets = np.asarray(surface_set.surface_offsets, dtype=np.int64)
        surface_positions = np.searchsorted(offsets[1:], global_indices, side="right")
        expected_ids = np.asarray(
            [surface_set.surfaces[int(position)].surface_id for position in surface_positions],
            dtype=np.int64,
        )
        actual_ids = np.asarray(surface_ids, dtype=np.int64)
        mismatches = np.flatnonzero(actual_ids != expected_ids)
        if mismatches.size:
            local_index = int(mismatches[0])
            raise ValueError(
                "ADIOS2 variable 'surface_id' does not match surface_offsets at "
                f"global index {int(global_indices[local_index])}: expected "
                f"{int(expected_ids[local_index])}, got {int(actual_ids[local_index])}."
            )

        for surface in surface_set.surfaces:
            local_mask = actual_ids == surface.surface_id
            self._validate_surface_geometry(
                surface,
                points[local_mask],
                normals[local_mask],
            )

        local_area_sums = np.array(
            [float(np.sum(area[actual_ids == surface.surface_id])) for surface in surface_set.surfaces],
            dtype=np.float64,
        )
        global_area_sums = self._global_surface_area_sums(
            local_area_sums,
            layout=layout,
            global_size=surface_set.global_size,
        )
        if global_area_sums is not None:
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

    def _validate_surface_geometry(
        self,
        surface: SurfaceMetadata,
        points: Array,
        normals: Array,
    ):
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
        face_names = np.asarray(
            (("x_min", "x_max"), ("y_min", "y_max"), ("z_min", "z_max")),
            dtype=object,
        )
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

    def _global_surface_area_sums(
        self,
        local_sums: Array,
        *,
        layout: SourceLayout,
        global_size: int,
    ):
        if layout.local_start == 0 and layout.local_count == int(global_size):
            return local_sums
        if self.comm is None or self.config.parallel.decomposition == "receiver":
            return None
        try:
            comm_size = int(self.comm.Get_size())
        except Exception:
            return None
        if comm_size <= 1:
            return None
        if hasattr(self.comm, "Allreduce"):
            global_sums = np.zeros_like(local_sums)
            self.comm.Allreduce(local_sums, global_sums)
            return global_sums
        if hasattr(self.comm, "allreduce"):
            return np.asarray(self.comm.allreduce(local_sums), dtype=float)
        return None

    def _available_variable_names(self):
        available_variables = getattr(self.io, "AvailableVariables", None)
        if available_variables is None:
            return None
        try:
            available = available_variables()
        except Exception:
            return None
        if available is None:
            return None
        return set(available)

    def _require_engine(self):
        if self.engine is None or self.io is None:
            raise RuntimeError("Adios2StreamSourceReader is not open.")
        return self.engine

    def _inquire_variable(self, name: str):
        var = self.io.InquireVariable(name)
        if not self._uses_permeable_contract():
            return var
        if var is None:
            return None
        try:
            return var if bool(var) else None
        except Exception:
            return None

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


def _adios_object_dtype(adios_object):

    raw_type = None
    type_method = getattr(adios_object, "Type", None)
    if callable(type_method):
        raw_type = type_method()
    elif type_method is not None:
        raw_type = type_method
    if raw_type is None:
        raw_type = getattr(adios_object, "dtype", None)

    aliases = {
        "double": "float64",
        "float64": "float64",
        "float": "float32",
        "float32": "float32",
        "int32_t": "int32",
        "int32": "int32",
        "uint32_t": "uint32",
        "uint32": "uint32",
        "int64_t": "int64",
        "int64": "int64",
        "uint64_t": "uint64",
        "uint64": "uint64",
        "string": "string",
        "str": "string",
    }
    raw_key = str(raw_type).strip().lower()
    if raw_key in aliases:
        return aliases[raw_key]
    if isinstance(raw_type, np.dtype):
        key = raw_type.name
    elif isinstance(raw_type, type) and issubclass(raw_type, np.generic):
        key = np.dtype(raw_type).name
    else:
        key = raw_key
        try:
            key = np.dtype(key).name
        except (TypeError, ValueError):
            pass
    return aliases.get(key, key)


def _adios_attribute_values(attribute):
    data_string_method = getattr(attribute, "DataString", None)
    if callable(data_string_method) and _adios_object_dtype(attribute) == "string":
        return data_string_method()
    data_method = getattr(attribute, "Data", None)
    if callable(data_method):
        return data_method()
    if data_method is not None:
        return data_method
    if hasattr(attribute, "data"):
        return attribute.data
    raise RuntimeError("ADIOS2 attribute object does not expose Data().")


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


def _validate_curle_dynamic_group(
    group: h5py.Group,
    group_name: str,
    *,
    n_source: int,
    source_file: str | Path,
):
    """
    Checks one Curle step, p and p_dot of shape (n_source,) with finite values and a finite time.
    """

    source_path = Path(source_file).resolve()
    group_path = f"/{group_name}"
    for name in ("p", "p_dot"):
        dataset_path = f"{group_path}/{name}"
        if name not in group:
            raise KeyError(
                f"Source file '{source_path}' is missing dataset "
                f"'{dataset_path}'."
            )
        actual_shape = tuple(group[name].shape)
        expected_shape = (int(n_source),)
        if actual_shape != expected_shape:
            raise ValueError(
                f"Source file '{source_path}' dataset '{dataset_path}' must "
                f"have shape {expected_shape}, got {actual_shape}."
            )
        values = np.asarray(group[name][...])
        if not _all_finite(values):
            raise ValueError(
                f"Source file '{source_path}' dataset '{dataset_path}' "
                "contains non-finite values."
            )

    attribute_path = f"{group_path}@time"
    if "time" not in group.attrs:
        raise KeyError(
            f"Source file '{source_path}' is missing attribute "
            f"'{attribute_path}'."
        )
    _finite_scalar_attribute(
        group.attrs["time"],
        f"Source file '{source_path}' attribute '{attribute_path}' must be finite.",
    )


def _validate_curle_time_series(
    steps: list[int],
    times: list[float],
    *,
    source_file: str | Path,
    require_fixed_dt: bool,
) -> None:
    """
    Checks that the times of the Curle steps increase.
    With require_fixed_dt the step must also be fixed.
    """

    if len(times) < 2:
        return
    source_path = Path(source_file).resolve()
    tau = np.asarray(times, dtype=float)
    increments = np.diff(tau)
    invalid = np.flatnonzero(~np.isfinite(increments) | (increments <= 0.0))
    if invalid.size:
        step = int(steps[int(invalid[0]) + 1])
        raise ValueError(
            f"Source file '{source_path}' attribute '/timestep_{step}@time' "
            "must be finite and greater than the previous "
            "time."
        )
    if require_fixed_dt and not np.allclose(
        increments, np.mean(increments), rtol=1.0e-8, atol=1.0e-12
    ):
        raise ValueError(
            f"Source file '{source_path}' selected timestep time attributes "
            "must have fixed cadence unless "
            "source.hdf5.time_interpolation.enabled=true, "
            f"min(dt)={float(np.min(increments)):.16e}, "
            f"max(dt)={float(np.max(increments)):.16e}."
        )


def _validate_permeable_dynamic_group(
    group: h5py.Group,
    group_name: str,
    *,
    n_source: int,
):
    for name in ("p", "p_dot", "u", "u_dot"):
        if name not in group:
            raise KeyError(f"{group_name} is missing dataset '{name}'.")
    if "time" not in group.attrs:
        raise KeyError(f"{group_name} is missing attribute 'time'.")

    has_rho = "rho" in group
    has_rho_dot = "rho_dot" in group
    if has_rho and not has_rho_dot:
        raise KeyError(
            f"{group_name} is missing dataset 'rho_dot' required when 'rho' is present."
        )
    if has_rho_dot and not has_rho:
        raise ValueError(
            f"{group_name} has dataset 'rho_dot' but no 'rho'. Provide both or neither."
        )

    expected_shapes = {
        "p": ((n_source,), "(n_source,)"),
        "p_dot": ((n_source,), "(n_source,)"),
        "u": ((n_source, 3), "(n_source, 3)"),
        "u_dot": ((n_source, 3), "(n_source, 3)"),
    }
    if has_rho:
        expected_shapes["rho"] = ((n_source,), "(n_source,)")
        expected_shapes["rho_dot"] = ((n_source,), "(n_source,)")

    for name, (expected_shape, expected_text) in expected_shapes.items():
        actual_shape = tuple(group[name].shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"{group_name}: {name} must have shape {expected_text}, got {actual_shape}."
            )

    for name in ("u", "u_dot", "rho", "rho_dot"):
        if name in group and np.dtype(group[name].dtype).name != "float64":
            raise ValueError(
                f"{group_name}: {name} must have dtype float64, got {group[name].dtype}."
            )

    if "DT" not in group.attrs:
        raise KeyError(f"{group_name} is missing attribute 'DT'.")

    time_value = _finite_scalar_attribute(
        group.attrs["time"],
        f"{group_name}: attribute 'time' must be finite.",
    )
    dt_value = _finite_scalar_attribute(
        group.attrs["DT"],
        f"{group_name}: attribute 'DT' must be finite and positive.",
    )
    if dt_value <= 0.0:
        raise ValueError(f"{group_name}: attribute 'DT' must be finite and positive.")

    return has_rho, time_value, dt_value


def validate_permeable_step_values(
    group_name: str,
    *,
    p: Array,
    p_dot: Array,
    u: Array,
    u_dot: Array,
    rho: Array | None = None,
    rho_dot: Array | None = None,
):
    """
    Checks that the arrays of a permeable step are finite and that rho is positive.
    """

    values_by_name = {
        "p": p,
        "p_dot": p_dot,
        "u": u,
        "u_dot": u_dot,
    }
    if rho is not None:
        values_by_name["rho"] = rho
    if rho_dot is not None:
        values_by_name["rho_dot"] = rho_dot

    for name, values in values_by_name.items():
        if not _all_finite(values):
            raise ValueError(f"{group_name}: {name} contains non-finite values.")

    if rho is not None and np.any(np.asarray(rho) <= 0.0):
        raise ValueError(f"{group_name}: rho must be positive.")


def _validate_permeable_static_values(file: h5py.File):
    points = np.asarray(file["static/points"][...])
    normals = np.asarray(file["static/normals"][...])
    area = np.asarray(file["static/area"][...])

    if not _all_finite(points):
        raise ValueError("HDF5 static source: points contain non-finite values.")
    if not _all_finite(normals):
        raise ValueError("HDF5 static source: normals contain non-finite values.")
    if np.any(~np.any(normals != 0.0, axis=1)):
        raise ValueError("HDF5 static source: normals must be non-zero.")
    if not _all_finite(area):
        raise ValueError("HDF5 static source: area contains non-finite values.")
    if np.any(area <= 0.0):
        raise ValueError("HDF5 static source: area must be positive.")


def _validate_permeable_time_series(
    steps: list[int],
    times: list[float],
    dts: list[float],
):
    if len(times) < 2:
        return

    tau = np.asarray(times, dtype=float)
    increments = np.diff(tau)
    if np.any(increments <= 0.0):
        raise ValueError("Source time vector must be strictly increasing.")

    mean_dt = float(np.mean(increments))
    if not np.allclose(increments, mean_dt, rtol=1.0e-8, atol=1.0e-12):
        raise ValueError(
            "Source time vector is not fixed-dt within tolerance. "
            f"min(dt)={float(np.min(increments)):.16e}, "
            f"max(dt)={float(np.max(increments)):.16e}, mean(dt)={mean_dt:.16e}."
        )

    expected_by_step = np.concatenate((increments[:1], increments))
    for step, dt_value, source_increment in zip(steps, dts, expected_by_step):
        if not np.isclose(dt_value, source_increment, rtol=1.0e-8, atol=1.0e-12):
            raise ValueError(
                f"timestep_{step}: attribute 'DT'={dt_value:.16e} does not match "
                f"the source-time increment {source_increment:.16e} within "
                "fixed-dt tolerance."
            )


def _finite_scalar_attribute(value, message: str):
    array = np.asarray(value)
    if (
        array.shape != ()
        or not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise ValueError(message)
    try:
        scalar = float(array)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(scalar):
        raise ValueError(message)
    return scalar


def _all_finite(values):
    try:
        return bool(np.all(np.isfinite(values)))
    except TypeError:
        return False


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
