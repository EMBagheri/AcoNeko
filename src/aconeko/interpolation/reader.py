"""
Reads the setup, the dynamic steps and the END step of a volume source BP file with ADIOS2.
"""

from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
import re
from typing import Iterator, Sequence

import numpy as np

from .contract import (
    ALL_GRADIENT_VARIABLES,
    LIGHTHILL,
    RecordKind,
    STATIC_VARIABLES,
    VolumeDynamicRecord,
    VolumeEndRecord,
    VolumeSourceAttributes,
    VolumeStaticData,
    _error,
    header_from_arrays,
    validate_selection_coverage,
)


_ADIOS_TYPE_NAMES = {
    "double": "float64",
    "float64": "float64",
    "float": "float32",
    "float32": "float32",
    "int32_t": "int32",
    "int32": "int32",
    "int64_t": "int64",
    "int64": "int64",
    "uint64_t": "uint64",
    "uint64": "uint64",
    "string": "string",
}

_STRING_ATTRIBUTES = {
    "contract_name",
    "producer_kind",
    "source_kind",
    "equation_form",
    "unknown_kind",
    "source_units",
    "derivative_locus",
    "window_application",
    "window_fingerprint",
    "float_type",
    "layout_order",
    "mesh_fingerprint",
    "region_policy",
    "derivative_scheme",
    "temporal_derivative_scheme",
}
_INTEGER_ATTRIBUTES = {
    "contract_major",
    "contract_minor",
    "minimum_consumer_minor",
    "expected_dynamic_steps",
    "producer_rank_count",
    "spatial_dimension",
    "nel_global",
    "lx",
    "ly",
    "lz",
    "nq_global",
    "region_count",
}
_FORMAT_ATTRIBUTES = {
    "contract_name": "the format name",
    "contract_major": "the major version",
    "contract_minor": "the minor version",
}
_FLOAT_ATTRIBUTES = {
    "source_dt",
    "time_origin",
    "fixed_dt_tolerance",
    "rho0",
    "c0",
}


def _shown(name: str) -> str:
    return _FORMAT_ATTRIBUTES.get(name, f"attribute '{name}'")


def _adios_dtype(value: object) -> str:
    type_method = getattr(value, "Type", None)
    raw = type_method() if callable(type_method) else getattr(value, "dtype", None)
    key = str(raw).strip().lower()
    return _ADIOS_TYPE_NAMES.get(key, key)


def _parse_block_vector(value: object, dimensions: int) -> tuple[int, ...]:
    if isinstance(value, (tuple, list, np.ndarray)):
        result = tuple(int(item) for item in value)
    else:
        result = tuple(int(item) for item in re.findall(r"-?\d+", str(value)))
    if len(result) != dimensions:
        raise _error("selection-metadata", "ADIOS2 block selection metadata is malformed.")
    return result


class SourceFileReader:
    """
    A class to read a volume source BP file step by step.

    Parameters
    ----------
    path : str or Path
        BP file of the source.
    """

    def __init__(self, path: str | Path):
        try:
            import adios2.bindings as adios2
        except ImportError as exc:
            raise RuntimeError(
                "reading a source file needs the adios2 Python package"
            ) from exc
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self._adios2 = adios2
        self._adios = adios2.ADIOS()
        self._io = self._adios.DeclareIO("aconeko_volume_source")
        self._engine = self._io.Open(str(self.path), adios2.Mode.Read)
        self._active_step = False
        self.attributes: VolumeSourceAttributes | None = None

    def close(self) -> None:
        if self._engine is None:
            return
        try:
            if self._active_step:
                self._engine.EndStep()
                self._active_step = False
        finally:
            self._engine.Close()
            self._engine = None

    def __enter__(self) -> SourceFileReader:
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.close()
        return False

    def _begin_step(self) -> bool:
        if self._engine is None:
            raise RuntimeError("the source file is closed")
        status = self._engine.BeginStep()
        self._active_step = status == self._adios2.StepStatus.OK
        return self._active_step

    def _end_step(self) -> None:
        self._engine.EndStep()
        self._active_step = False

    def _available_variables(self) -> set[str]:
        return set(self._io.AvailableVariables() or {})

    def _attribute(self, name: str, dtype: str):
        attribute = self._io.InquireAttribute(name)
        if attribute is None or not bool(attribute):
            return None
        actual_dtype = _adios_dtype(attribute)
        if actual_dtype != dtype:
            raise _error(
                "attribute-type",
                f"{_shown(name)} must have dtype {dtype}, got {actual_dtype}.",
            )
        if dtype == "string":
            return [str(value) for value in attribute.DataString()]
        return np.asarray(attribute.Data()).reshape(-1)

    def _scalar_attribute(self, name: str, dtype: str):
        values = self._attribute(name, dtype)
        if values is None:
            raise _error("missing-attribute", f"{_shown(name)} is missing from the source file.")
        if len(values) != 1:
            raise _error("attribute-shape", f"{_shown(name)} must be scalar.")
        return values[0]

    def _read_attributes(self) -> VolumeSourceAttributes:
        values: dict[str, object] = {}
        for field in fields(VolumeSourceAttributes):
            name = field.name
            if name in _STRING_ATTRIBUTES:
                values[name] = str(self._scalar_attribute(name, "string"))
            elif name in _INTEGER_ATTRIBUTES:
                values[name] = int(self._scalar_attribute(name, "int64"))
            elif name in _FLOAT_ATTRIBUTES:
                values[name] = float(self._scalar_attribute(name, "float64"))
            elif name == "required_features":
                encoded = self._attribute(name, "string")
                if encoded is None:
                    raise _error("missing-attribute", "attribute 'required_features' is missing from the source file.")
                if len(encoded) == 1 and encoded[0].startswith("["):
                    try:
                        decoded = json.loads(encoded[0])
                    except ValueError as exc:
                        raise _error(
                            "required-features-encoding",
                            "required_features must be a JSON list of strings.",
                        ) from exc
                    if not isinstance(decoded, list):
                        raise _error(
                            "required-features-encoding",
                            "required_features must be a JSON list of strings.",
                        )
                    values[name] = tuple(decoded)
                else:
                    values[name] = tuple(encoded)
            elif name == "element_type":
                element_type = self._attribute(name, "string")
                if element_type is not None and len(element_type) != 1:
                    raise _error("attribute-shape", "attribute 'element_type' must be scalar.")
                values[name] = None if element_type is None else element_type[0]
            else:
                raise AssertionError(f"unmapped attribute {name}")
        return VolumeSourceAttributes(**values)

    def _read_array(self, name: str, dtype: str, shape: Sequence[int]) -> np.ndarray:
        """
        Checks the dtype, the shape and the block selections of one variable and reads it from the current step.
        """
        variable = self._io.InquireVariable(name)
        if variable is None or not bool(variable):
            raise _error("missing-variable", f"mandatory variable '{name}' is missing.")
        actual_dtype = _adios_dtype(variable)
        if actual_dtype != dtype:
            raise _error(
                "variable-type",
                f"variable '{name}' must have dtype {dtype}, got {actual_dtype}.",
            )
        expected_shape = tuple(int(value) for value in shape)
        actual_shape = tuple(int(value) for value in variable.Shape())
        if actual_shape != expected_shape:
            raise _error(
                "variable-shape",
                f"variable '{name}' must have shape {expected_shape}, got {actual_shape}.",
            )
        try:
            blocks = self._engine.BlocksInfo(name, int(self._engine.CurrentStep()))
        except Exception as exc:
            raise _error(
                "selection-metadata",
                f"ADIOS2 block selection metadata is unavailable for variable '{name}'.",
            ) from exc
        validate_selection_coverage(
            name,
            expected_shape,
            [
                (
                    _parse_block_vector(block.get("Start", ()), len(expected_shape)),
                    _parse_block_vector(block.get("Count", ()), len(expected_shape)),
                )
                for block in blocks
            ],
        )
        output = np.empty(expected_shape, dtype=np.dtype(dtype))
        if output.size:
            variable.SetSelection(([0] * len(expected_shape), list(expected_shape)))
            self._engine.Get(variable, output, self._adios2.Mode.Sync)
        return output

    def read_setup(self) -> tuple[VolumeSourceAttributes, VolumeStaticData]:
        """
        Reads the attributes and the static variables (coordinates, weights, window values and regions) from the first step.

        Returns
        -------
        attributes : VolumeSourceAttributes
            Attributes of the source file such as source_kind and source_dt.
        static : VolumeStaticData
            Element and point IDs, coordinates, w_jacobian, window_value and the region arrays.
        """

        if self.attributes is not None:
            raise RuntimeError("the setup step has been read already")
        if not self._begin_step():
            raise _error("missing-setup", "the file holds no setup step.")
        available = self._available_variables()
        missing = sorted(set(STATIC_VARIABLES) - available)
        if missing:
            raise _error(
                "missing-variable", f"the setup step is missing variable '{missing[0]}'."
            )
        if available - set(STATIC_VARIABLES):
            raise _error(
                "setup-step", "the first step must contain only the static setup variables."
            )
        attributes = self._read_attributes()
        tensor = (attributes.nel_global, attributes.lz, attributes.ly, attributes.lx)
        values: dict[str, np.ndarray] = {
            "element_gid": self._read_array("element_gid", "int64", (attributes.nel_global,)),
            "point_gid": self._read_array("point_gid", "int64", tensor),
        }
        for name in ("x", "y", "z", "w_jacobian", "window_value"):
            values[name] = self._read_array(name, "float64", tensor)
        regions = attributes.region_count
        offsets = self._read_array("region_element_offsets", "int64", (regions + 1,))
        values["region_element_offsets"] = offsets
        for name, shape, dtype in (
            ("region_type", (regions,), "int32"),
            ("region_id", (regions,), "int32"),
            ("box_min", (regions, 3), "float64"),
            ("box_max", (regions, 3), "float64"),
            ("sphere_center", (regions, 3), "float64"),
            ("sphere_radius", (regions,), "float64"),
            ("window_core", (regions, 3), "float64"),
            ("window_width", (regions, 3), "float64"),
            ("region_element_gid", (int(offsets[-1]),), "int64"),
            ("derivative_stencil_layers", (3,), "int32"),
        ):
            values[name] = self._read_array(name, dtype, shape)
        self._end_step()
        self.attributes = attributes
        return attributes, VolumeStaticData(**values)

    def records(self) -> Iterator[VolumeDynamicRecord | VolumeEndRecord]:
        """
        Yields the dynamic steps one by one and finally the END step.
        A dynamic step has the variables source, element_integral_source and element_crc64.
        Lighthill sources add lighthill_h and element_integral_h. Gradient variables are read only if the step has them.
        """

        attributes = self.attributes
        if attributes is None:
            raise RuntimeError("read_setup() must be called before records()")
        nel = attributes.nel_global
        tensor = (nel, attributes.lz, attributes.ly, attributes.lx)
        while self._begin_step():
            available = frozenset(self._available_variables())
            # Step header from step_int and step_real
            header = header_from_arrays(
                self._read_array("step_int", "int64", (attributes.producer_rank_count, 3)),
                self._read_array("step_real", "float64", (attributes.producer_rank_count, 2)),
                attributes.producer_rank_count,
            )
            # END step, no arrays to read
            if header.record_kind == int(RecordKind.END):
                self._end_step()
                yield VolumeEndRecord(header=header, present_variables=available)
                continue
            arrays: dict[str, np.ndarray] = {
                "source": self._read_array("source", "float64", tensor),
                "element_integral_source": self._read_array(
                    "element_integral_source", "float64", (nel,)
                ),
                "element_crc64": self._read_array("element_crc64", "uint64", (nel,)),
            }
            if attributes.source_kind == LIGHTHILL:
                arrays["lighthill_h"] = self._read_array("lighthill_h", "float64", (*tensor, 3))
                arrays["element_integral_h"] = self._read_array(
                    "element_integral_h", "float64", (nel, 3)
                )
            for name in sorted(available & ALL_GRADIENT_VARIABLES):
                arrays[name] = self._read_array(name, "float64", (nel, 3))
            self._end_step()
            yield VolumeDynamicRecord(header=header, present_variables=available, **arrays)

