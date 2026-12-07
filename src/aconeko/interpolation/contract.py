"""
Checks of the volume source BP file against the contract aconeko.volume_source 1.0 and 1.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import hashlib
import math
import re
from typing import Iterable, Sequence

import numpy as np


CONTRACT_NAME = "aconeko.volume_source"
CONTRACT_MAJOR = 1
SPECTRAL_CONTRACT_MINOR = 0
CONTRACT_MINOR = 1

SPECTRAL_TENSOR = "spectral_tensor"
ONE_POINT = "one_point"

LIGHTHILL = "lighthill_pressure_rhs"
PCWE_NONCONVECTIVE = "pcwe_nonconvective_potential_rhs"
SOURCE_KINDS = (LIGHTHILL, PCWE_NONCONVECTIVE)

COMMON_REQUIRED_FEATURES = frozenset(
    ("static-element-set", "native-quadrature", "explicit-end", "exact-step-count")
)
FORMULATION_FEATURES = {
    LIGHTHILL: "lighthill-ready-source",
    PCWE_NONCONVECTIVE: "pcwe-nonconvective-ready-source",
}
IMPLEMENTED_FEATURES = frozenset(
    set(COMMON_REQUIRED_FEATURES) | set(FORMULATION_FEATURES.values())
)

REGION_BOX = 1
REGION_SPHERE = 2
REGION_POLICY = "complete-element-fully-inside"
LAYOUT_ORDER = "element_gid,k,j,i"
DERIVATIVE_LOCUS = "producer_native_discretization"


@dataclass(frozen=True)
class _Formulation:
    equation_form: str
    unknown_kind: str
    source_units: str
    window_application: str


FORMULATIONS = {
    LIGHTHILL: _Formulation(
        equation_form=(
            "c0^-2*d2(p^a)/dt2-laplacian(p^a)=div(div(T_windowed))"
        ),
        unknown_kind="acoustic_pressure",
        source_units="Pa/m²",
        window_application="window_T_before_both_lighthill_divergences",
    ),
    PCWE_NONCONVECTIVE: _Formulation(
        equation_form=(
            "c0^-2*d2(Phi^a)/dt2-laplacian(Phi^a)="
            "-(b_IO/(c0^2*rho0))*partial(p_ic)/partial(t)"
        ),
        unknown_kind="acoustic_velocity_potential",
        source_units="s⁻¹",
        window_application="window_b_IO_on_nonconvective_pcwe_ready_rhs",
    ),
}


class RecordKind(IntEnum):
    DYNAMIC = 1
    END = 2


class VolumeSourceContractError(ValueError):
    """
    Error for a source file that breaks the contract.
    """

    def __init__(self, code: str, message: str):
        self.code = str(code)
        super().__init__(message)


def _error(code: str, message: str) -> VolumeSourceContractError:
    return VolumeSourceContractError(code, f"{CONTRACT_NAME}: {message}")


@dataclass(frozen=True)
class VolumeSourceAttributes:
    """
    Scalar attributes of the setup step.
    """

    contract_name: str
    contract_major: int
    contract_minor: int
    minimum_consumer_minor: int
    required_features: tuple[str, ...]
    producer_kind: str
    source_kind: str
    equation_form: str
    unknown_kind: str
    source_units: str
    derivative_locus: str
    window_application: str
    window_fingerprint: str
    expected_dynamic_steps: int
    source_dt: float
    time_origin: float
    fixed_dt_tolerance: float
    producer_rank_count: int
    spatial_dimension: int
    float_type: str
    nel_global: int
    lx: int
    ly: int
    lz: int
    nq_global: int
    layout_order: str
    mesh_fingerprint: str
    region_count: int
    region_policy: str
    rho0: float
    c0: float
    derivative_scheme: str
    temporal_derivative_scheme: str
    element_type: str | None = None

    @property
    def resolved_element_type(self) -> str:
        """
        Element type, spectral_tensor if the attribute element_type is absent.
        """

        return SPECTRAL_TENSOR if self.element_type is None else self.element_type


@dataclass(frozen=True)
class VolumeStaticData:
    """
    Static arrays of the setup step (coordinates, w_jacobian, window values and the region data) in element_gid order.
    """

    element_gid: np.ndarray
    point_gid: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    w_jacobian: np.ndarray
    window_value: np.ndarray
    region_type: np.ndarray
    region_id: np.ndarray
    box_min: np.ndarray
    box_max: np.ndarray
    sphere_center: np.ndarray
    sphere_radius: np.ndarray
    window_core: np.ndarray
    window_width: np.ndarray
    region_element_offsets: np.ndarray
    region_element_gid: np.ndarray
    derivative_stencil_layers: np.ndarray


@dataclass(frozen=True)
class VolumeSetupRecord:
    attributes: VolumeSourceAttributes
    static: VolumeStaticData


@dataclass(frozen=True)
class VolumeRecordHeader:
    record_kind: int
    sequence_index: int
    producer_step: int
    time: float
    source_dt: float


@dataclass(frozen=True)
class VolumeDynamicRecord:
    header: VolumeRecordHeader
    source: np.ndarray
    element_integral_source: np.ndarray
    element_crc64: np.ndarray
    lighthill_h: np.ndarray | None = None
    element_integral_h: np.ndarray | None = None
    present_variables: frozenset[str] | None = None
    source_gradient: np.ndarray | None = None
    lighthill_h_x_gradient: np.ndarray | None = None
    lighthill_h_y_gradient: np.ndarray | None = None
    lighthill_h_z_gradient: np.ndarray | None = None


@dataclass(frozen=True)
class VolumeEndRecord:
    header: VolumeRecordHeader
    present_variables: frozenset[str] = frozenset(("step_int", "step_real"))


STATIC_ELEMENT_VARIABLES = (
    "element_gid",
    "point_gid",
    "x",
    "y",
    "z",
    "w_jacobian",
    "window_value",
)
STATIC_METADATA_VARIABLES = (
    "region_type",
    "region_id",
    "box_min",
    "box_max",
    "sphere_center",
    "sphere_radius",
    "window_core",
    "window_width",
    "region_element_offsets",
    "region_element_gid",
    "derivative_stencil_layers",
)
STATIC_VARIABLES = frozenset(STATIC_ELEMENT_VARIABLES + STATIC_METADATA_VARIABLES)
DYNAMIC_COMMON_VARIABLES = frozenset(
    ("step_int", "step_real", "source", "element_integral_source", "element_crc64")
)
LIGHTHILL_VARIABLES = frozenset(("lighthill_h", "element_integral_h"))
SOURCE_GRADIENT_VARIABLE = "source_gradient"
LIGHTHILL_GRADIENT_VARIABLES = (
    "lighthill_h_x_gradient",
    "lighthill_h_y_gradient",
    "lighthill_h_z_gradient",
)
ALL_GRADIENT_VARIABLES = frozenset(
    (SOURCE_GRADIENT_VARIABLE, *LIGHTHILL_GRADIENT_VARIABLES)
)


def gradient_variables(source_kind: str) -> tuple[str, ...]:
    """
    Returns the names of the gradient arrays of a source kind.
    """

    if source_kind == PCWE_NONCONVECTIVE:
        return (SOURCE_GRADIENT_VARIABLE,)
    if source_kind == LIGHTHILL:
        return (SOURCE_GRADIENT_VARIABLE, *LIGHTHILL_GRADIENT_VARIABLES)
    raise ValueError(f"unknown source kind {source_kind!r}")


def _is_integer(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def required_features(source_kind: str) -> tuple[str, ...]:
    if source_kind not in FORMULATION_FEATURES:
        raise ValueError(f"unknown source kind {source_kind!r}")
    return tuple(
        sorted(set(COMMON_REQUIRED_FEATURES) | {FORMULATION_FEATURES[source_kind]})
    )


def _little_endian(array: np.ndarray, dtype: str) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(array, dtype=np.dtype(dtype)))


def _hash_arrays(arrays: Iterable[tuple[np.ndarray, str]]) -> str:
    digest = hashlib.sha256()
    for array, dtype in arrays:
        digest.update(_little_endian(array, dtype).tobytes(order="C"))
    return digest.hexdigest()


def mesh_fingerprint(static: VolumeStaticData, lx: int, ly: int, lz: int) -> str:
    """
    SHA-256 of element_gid, point_gid, x, y, z, lx, ly, lz and w_jacobian.
    """

    return _hash_arrays(
        (
            (static.element_gid, "<i8"),
            (static.point_gid, "<i8"),
            (static.x, "<f8"),
            (static.y, "<f8"),
            (static.z, "<f8"),
            (np.asarray((lx, ly, lz)), "<i8"),
            (static.w_jacobian, "<f8"),
        )
    )


def _half_hann(zeta: np.ndarray, core: float, width: float) -> np.ndarray:
    zeta = np.asarray(zeta, dtype=np.float64)
    result = np.ones_like(zeta)
    transition = (zeta >= core) & (zeta <= core + width)
    result[transition] = 0.5 * (
        1.0 + np.cos(np.pi * (zeta[transition] - core) / width)
    )
    result[zeta > core + width] = 0.0
    return result


def region_window_values(static: VolumeStaticData) -> np.ndarray:
    """
    Computes the half-Hann window of each box or sphere region at the source points, shape (n_regions, nel, lz, ly, lx).
    """

    count = int(np.asarray(static.region_type).size)
    result = np.empty((count, *np.asarray(static.x).shape), dtype=np.float64)
    for region in range(count):
        region_type = int(static.region_type[region])
        core = np.asarray(static.window_core[region], dtype=np.float64)
        width = np.asarray(static.window_width[region], dtype=np.float64)
        if region_type == REGION_BOX:
            center = 0.5 * (
                np.asarray(static.box_min[region], dtype=np.float64)
                + np.asarray(static.box_max[region], dtype=np.float64)
            )
            value = np.ones_like(static.x, dtype=np.float64)
            for axis, coordinate in enumerate((static.x, static.y, static.z)):
                value *= _half_hann(np.abs(coordinate - center[axis]), core[axis], width[axis])
            result[region] = value
        elif region_type == REGION_SPHERE:
            center = np.asarray(static.sphere_center[region], dtype=np.float64)
            radius = np.sqrt(
                (static.x - center[0]) ** 2
                + (static.y - center[1]) ** 2
                + (static.z - center[2]) ** 2
            )
            result[region] = _half_hann(radius, float(core[0]), float(width[0]))
        else:
            raise _error(
                "region-type", "region_type contains a value other than 1=box or 2=sphere."
            )
    return result


def combined_window_value(region_values: np.ndarray) -> np.ndarray:
    return 1.0 - np.prod(1.0 - np.asarray(region_values, dtype=np.float64), axis=0)


def window_fingerprint(static: VolumeStaticData) -> str:
    reconstructed = combined_window_value(region_window_values(static))
    return _hash_arrays(
        (
            (static.region_type, "<i4"),
            (static.region_id, "<i4"),
            (static.box_min, "<f8"),
            (static.box_max, "<f8"),
            (static.sphere_center, "<f8"),
            (static.sphere_radius, "<f8"),
            (static.window_core, "<f8"),
            (static.window_width, "<f8"),
            (static.region_element_offsets, "<i8"),
            (static.region_element_gid, "<i8"),
            (static.derivative_stencil_layers, "<i4"),
            (reconstructed, "<f8"),
        )
    )


_CRC64_POLYNOMIAL = 0x42F0E1EBA9EA3693


def _crc64_table() -> np.ndarray:
    values = []
    for byte in range(256):
        crc = byte << 56
        for _ in range(8):
            crc = ((crc << 1) ^ _CRC64_POLYNOMIAL) if crc & (1 << 63) else crc << 1
            crc &= 0xFFFFFFFFFFFFFFFF
        values.append(crc)
    return np.asarray(values, dtype=np.uint64)


_CRC64_TABLE = _crc64_table()


def crc64_ecma182_rows(payload: np.ndarray) -> np.ndarray:
    """
    Computes the CRC-64/ECMA-182 of each byte row with a lookup table, starting from zero.
    """

    rows = np.ascontiguousarray(payload, dtype=np.uint8)
    crc = np.zeros(rows.shape[0], dtype=np.uint64)
    shift_out = np.uint64(56)
    shift_in = np.uint64(8)
    for column in range(rows.shape[1]):
        index = ((crc >> shift_out) ^ rows[:, column]) & np.uint64(0xFF)
        crc = _CRC64_TABLE[index.astype(np.intp)] ^ (crc << shift_in)
    return crc


def element_crc64(
    source_kind: str,
    source: np.ndarray,
    element_integral_source: np.ndarray,
    lighthill_h: np.ndarray | None = None,
    element_integral_h: np.ndarray | None = None,
    source_gradient: np.ndarray | None = None,
    lighthill_h_x_gradient: np.ndarray | None = None,
    lighthill_h_y_gradient: np.ndarray | None = None,
    lighthill_h_z_gradient: np.ndarray | None = None,
) -> np.ndarray:
    """
    Computes the CRC-64 of each element over the little-endian float64 bytes of source, lighthill_h, the gradients, element_integral_source and element_integral_h, in this order.
    Absent arrays are left out.
    """

    source = np.asarray(source)
    nel = int(source.shape[0])
    gradient_values = {
        "source_gradient": source_gradient,
        "lighthill_h_x_gradient": lighthill_h_x_gradient,
        "lighthill_h_y_gradient": lighthill_h_y_gradient,
        "lighthill_h_z_gradient": lighthill_h_z_gradient,
    }
    expected_gradient_names = gradient_variables(source_kind)
    present_gradient_names = tuple(
        name for name in expected_gradient_names if gradient_values[name] is not None
    )
    if present_gradient_names and len(present_gradient_names) != len(
        expected_gradient_names
    ):
        raise ValueError(
            f"{source_kind} CRC requires its complete gradient family"
        )
    unexpected_gradient_names = tuple(sorted(
        name
        for name in ALL_GRADIENT_VARIABLES - set(expected_gradient_names)
        if gradient_values[name] is not None
    ))
    if unexpected_gradient_names:
        raise ValueError(
            f"{source_kind} CRC does not permit gradient '{unexpected_gradient_names[0]}'"
        )
    if source_kind == LIGHTHILL and (lighthill_h is None or element_integral_h is None):
        raise ValueError("Lighthill CRC requires lighthill_h and element_integral_h")
    fields = [source]
    if source_kind == LIGHTHILL:
        fields.append(lighthill_h)
    fields.extend(
        gradient_values[name]
        for name in expected_gradient_names
        if gradient_values[name] is not None
    )
    fields.append(element_integral_source)
    if source_kind == LIGHTHILL:
        fields.append(element_integral_h)
    payload = np.concatenate(
        [_little_endian(value, "<f8").reshape(nel, -1) for value in fields], axis=1
    )
    return crc64_ecma182_rows(payload.view(np.uint8).reshape(nel, -1))


def _dtype_name(array: np.ndarray) -> str:
    return np.asarray(array).dtype.name


def _require_array(
    name: str,
    value: np.ndarray,
    dtype: str,
    shape: tuple[int, ...],
) -> np.ndarray:
    array = np.asarray(value)
    actual_dtype = _dtype_name(array)
    if actual_dtype != dtype:
        raise _error(
            "variable-type",
            f"variable '{name}' must have dtype {dtype}, got {actual_dtype}.",
        )
    if tuple(array.shape) != tuple(shape):
        raise _error(
            "variable-shape",
            f"variable '{name}' must have shape {tuple(shape)}, got {tuple(array.shape)}.",
        )
    return array


def _canonical_nan_mask(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values.view(np.uint64) == np.uint64(0x7FF8000000000000)


def canonical_nan_array(shape: tuple[int, ...]) -> np.ndarray:
    bits = np.full(shape, np.uint64(0x7FF8000000000000), dtype=np.uint64)
    return bits.view(np.float64)


def _face_indices(axis: int, side: int) -> tuple[object, object, object, object]:
    selection: list[object] = [slice(None), slice(None), slice(None), slice(None)]
    # Arrays are ordered (element, k, j, i)
    selection[3 - axis] = 0 if side == 0 else -1
    return tuple(selection)  # type: ignore[return-value]


def _face_signature(static: VolumeStaticData, element: int, axis: int, side: int) -> bytes:
    selection = _face_indices(axis, side)
    selection = (element, *selection[1:])
    points = np.column_stack(
        (
            np.asarray(static.x[selection]).reshape(-1),
            np.asarray(static.y[selection]).reshape(-1),
            np.asarray(static.z[selection]).reshape(-1),
        )
    )
    order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
    return hashlib.sha256(_little_endian(points[order], "<f8").tobytes()).digest()


def _validate_positive_orientation(static: VolumeStaticData) -> None:
    shape = np.asarray(static.x).shape
    for element in range(shape[0]):
        jacobian = np.empty(shape[1:] + (3, 3), dtype=np.float64)
        for row, coordinate in enumerate((static.x[element], static.y[element], static.z[element])):
            for column, tensor_axis in enumerate((2, 1, 0)):
                jacobian[..., row, column] = np.gradient(coordinate, axis=tensor_axis)
        determinant = np.linalg.det(jacobian)
        if not np.all(np.isfinite(determinant)) or np.any(determinant <= 0.0):
            raise _error(
                "jacobian-orientation",
                "static coordinates must have positive Jacobian orientation at every point.",
            )


def _validate_boundary_and_halo(
    static: VolumeStaticData, reconstructed: np.ndarray
) -> None:
    nel = int(reconstructed.shape[0])
    face_map: dict[bytes, list[tuple[int, int, int]]] = {}
    for element in range(nel):
        for axis in range(3):
            for side in range(2):
                signature = _face_signature(static, element, axis, side)
                face_map.setdefault(signature, []).append((element, axis, side))
    for entries in face_map.values():
        if len(entries) > 2:
            raise _error(
                "region-boundary",
                "static element faces overlap more than twice in the compact set.",
            )
        if len(entries) == 1:
            element, axis, side = entries[0]
            selection = _face_indices(axis, side)
            selection = (element, *selection[1:])
            if np.any(reconstructed[selection] != 0.0):
                raise _error(
                    "window-boundary",
                    "window_value must be zero on every compact-support boundary face.",
                )

    stencil = np.asarray(static.derivative_stencil_layers, dtype=np.int32)
    if not np.any(stencil):
        return
    zero_element = np.all(reconstructed == 0.0, axis=(1, 2, 3))
    for axis in range(3):
        layers = int(stencil[axis])
        if layers == 0:
            continue
        outer_elements = set()
        for entries in face_map.values():
            if len(entries) == 1 and entries[0][1] == axis:
                outer_elements.add(entries[0][0])
        if not outer_elements or any(not zero_element[element] for element in outer_elements):
            raise _error(
                "window-halo",
                "derivative_stencil_layers exceeds the complete zero-element halo.",
            )
        # Peel further zero layers across shared faces
        frontier = set(outer_elements)
        visited = set(frontier)
        for _ in range(1, layers):
            next_frontier: set[int] = set()
            for entries in face_map.values():
                if len(entries) != 2 or entries[0][1] != axis or entries[1][1] != axis:
                    continue
                first, second = entries[0][0], entries[1][0]
                if first in frontier and second not in visited:
                    next_frontier.add(second)
                if second in frontier and first not in visited:
                    next_frontier.add(first)
            if not next_frontier or any(not zero_element[element] for element in next_frontier):
                raise _error(
                    "window-halo",
                    "derivative_stencil_layers exceeds the complete zero-element halo.",
                )
            visited.update(next_frontier)
            frontier = next_frontier


def validate_selection_coverage(
    name: str,
    global_shape: Sequence[int],
    blocks: Iterable[tuple[Sequence[int], Sequence[int]]],
) -> None:
    """
    The blocks written by the producer ranks have to cover the first axis of a variable once and the other axes completely.
    """

    shape = tuple(int(value) for value in global_shape)
    ranges: list[tuple[int, int]] = []
    for start_value, count_value in blocks:
        start = tuple(int(value) for value in start_value)
        count = tuple(int(value) for value in count_value)
        if len(start) != len(shape) or len(count) != len(shape):
            raise _error(
                "selection-shape", f"variable '{name}' selection rank does not match its shape."
            )
        if count[0] == 0:
            continue
        if any(start[axis] != 0 for axis in range(1, len(shape))) or any(
            count[axis] != shape[axis] for axis in range(1, len(shape))
        ):
            raise _error(
                "selection-shape",
                f"variable '{name}' selections must span every trailing dimension.",
            )
        if start[0] < 0 or count[0] < 0 or start[0] + count[0] > shape[0]:
            raise _error(
                "selection-bounds", f"variable '{name}' has an out-of-bounds selection."
            )
        ranges.append((start[0], start[0] + count[0]))
    ranges.sort()
    expected = 0
    for start, stop in ranges:
        if start < expected:
            raise _error(
                "selection-duplicate",
                f"variable '{name}' producer selections overlap at global index {start}.",
            )
        if start > expected:
            raise _error(
                "selection-gap",
                f"variable '{name}' producer selections have a gap at global index {expected}.",
            )
        expected = stop
    if expected != shape[0]:
        raise _error(
            "selection-gap",
            f"variable '{name}' producer selections have a gap at global index {expected}.",
        )


def header_from_arrays(
    step_int: np.ndarray, step_real: np.ndarray, rank_count: int
) -> VolumeRecordHeader:
    """
    Builds the step header from row 0 of step_int (kind, sequence_index, producer_step) and of step_real (time, source_dt).
    """

    step_int = _require_array("step_int", step_int, "int64", (int(rank_count), 3))
    step_real = _require_array("step_real", step_real, "float64", (int(rank_count), 2))
    if not np.all(step_int == step_int[0]):
        raise _error(
            "header-rank-agreement", "every producer rank must write identical step_int rows."
        )
    real_bits = np.ascontiguousarray(step_real).view(np.uint64)
    if not np.all(real_bits == real_bits[0]):
        raise _error(
            "header-rank-agreement", "every producer rank must write bit-identical step_real rows."
        )
    if not np.all(np.isfinite(step_real)):
        raise _error("header-nonfinite", "step_real must contain only finite values.")
    return VolumeRecordHeader(
        record_kind=int(step_int[0, 0]),
        sequence_index=int(step_int[0, 1]),
        producer_step=int(step_int[0, 2]),
        time=float(step_real[0, 0]),
        source_dt=float(step_real[0, 1]),
    )


class VolumeSourceValidator:
    """
    Validator of one source file, fed with the setup step, then the dynamic steps and last the END step.
    """

    def __init__(
        self,
        *,
        lighthill_source_integral_floor: float,
        lighthill_h_integral_floor: float,
    ):
        for name, value in (
            ("lighthill_source_integral_floor", lighthill_source_integral_floor),
            ("lighthill_h_integral_floor", lighthill_h_integral_floor),
        ):
            if not np.isfinite(value) or value < 0.0:
                raise _error("config-integral-floor", f"{name} must be finite and nonnegative.")
        self.lighthill_source_integral_floor = float(lighthill_source_integral_floor)
        self.lighthill_h_integral_floor = float(lighthill_h_integral_floor)
        self.setup: VolumeSetupRecord | None = None
        self.next_sequence = 0
        self.last_producer_step = -1
        self.ended = False
        self._region_weights: np.ndarray | None = None
        self._independent_regions: np.ndarray | None = None
        self._source_characteristic_scale: float | None = None
        self._h_characteristic_scale: np.ndarray | None = None
        self._gradient_step_presence: bool | None = None

    def validate_setup(
        self,
        attributes: VolumeSourceAttributes,
        static: VolumeStaticData,
    ) -> VolumeSetupRecord:
        """
        Validates the attributes and static arrays and keeps the zone weights of the regions for the Crighton sums.
        """
        if self.setup is not None:
            raise _error("duplicate-setup", "the file must contain exactly one static setup step.")
        self._validate_attributes(attributes)
        self._validate_static(attributes, static)
        self.setup = VolumeSetupRecord(attributes=attributes, static=static)
        region_values = region_window_values(static)
        denominator = np.sum(region_values, axis=0)
        self._region_weights = np.divide(
            region_values,
            denominator[None, ...],
            out=np.zeros_like(region_values),
            where=denominator[None, ...] != 0.0,
        )
        # Regions whose window support no other region overlaps
        support = region_values > 0.0
        overlap = np.any(support & (np.sum(support, axis=0) > 1)[None, ...], axis=(1, 2, 3, 4))
        self._independent_regions = np.flatnonzero(np.any(support, axis=(1, 2, 3, 4)) & ~overlap)
        active = denominator > 0.0
        if np.any(active):
            partition = np.sum(self._region_weights, axis=0)
            if not np.allclose(
                partition[active],
                1.0,
                rtol=64.0 * np.finfo(np.float64).eps,
                atol=64.0 * np.finfo(np.float64).eps,
            ):
                raise _error(
                    "region-normalization",
                    "normalized diagnostic region weights must sum to one at every active point.",
                )
        return self.setup

    def _validate_attributes(self, attributes: VolumeSourceAttributes) -> None:
        if attributes.contract_name != CONTRACT_NAME:
            raise _error(
                "contract-name", "the format name of the source file is not 'aconeko.volume_source'."
            )
        if not (_is_integer(attributes.contract_major) and _is_integer(attributes.contract_minor)):
            raise _error("attribute-type", "the version numbers of the source file must be integers.")
        for name in (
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
        ):
            if not _is_integer(getattr(attributes, name)):
                raise _error("attribute-type", f"attribute '{name}' must be an integer.")
        if int(attributes.contract_major) != CONTRACT_MAJOR:
            raise _error(
                "contract-major",
                f"unsupported major version {int(attributes.contract_major)} of the source file, expected 1.",
            )
        if int(attributes.contract_minor) < 0 or int(attributes.minimum_consumer_minor) < 0:
            raise _error(
                "contract-minor", "the minor version and minimum_consumer_minor must be nonnegative."
            )
        if attributes.element_type is not None and not isinstance(
            attributes.element_type, str
        ):
            raise _error(
                "attribute-type", "attribute 'element_type' must be a string scalar."
            )
        if (
            attributes.element_type is not None
            and int(attributes.contract_minor) < 1
        ):
            raise _error(
                "element-type-version",
                "attribute 'element_type' requires minor version 1 or newer, "
                f"got {int(attributes.contract_minor)}.",
            )
        if int(attributes.minimum_consumer_minor) > int(attributes.contract_minor):
            raise _error(
                "contract-minor",
                "minimum_consumer_minor cannot exceed the minor version of the file.",
            )
        if CONTRACT_MINOR < int(attributes.minimum_consumer_minor):
            raise _error(
                "contract-minor",
                f"this reader reads minor version {CONTRACT_MINOR}, below "
                f"minimum_consumer_minor {int(attributes.minimum_consumer_minor)}.",
            )
        if attributes.element_type is not None:
            if attributes.element_type != ONE_POINT:
                raise _error(
                    "element-type",
                    "attribute 'element_type' must be exactly 'one_point' when present. "
                    "Omit it for spectral tensor elements.",
                )
            if int(attributes.minimum_consumer_minor) < 1:
                raise _error(
                    "element-type-version",
                    "minimum_consumer_minor must be at least 1 when element_type is present.",
                )
        features = tuple(attributes.required_features)
        if any(not isinstance(value, str) for value in features) or features != tuple(
            sorted(set(features))
        ):
            raise _error(
                "required-features-order",
                "required_features must be a sorted list of unique strings.",
            )
        if attributes.source_kind not in SOURCE_KINDS:
            raise _error(
                "source-kind",
                "source_kind must be exactly 'lighthill_pressure_rhs' or "
                "'pcwe_nonconvective_potential_rhs'.",
            )
        mandatory = set(required_features(attributes.source_kind))
        missing = sorted(mandatory - set(features))
        if missing:
            raise _error(
                "required-feature-missing",
                f"required_features is missing mandatory feature '{missing[0]}'.",
            )
        unknown = sorted(set(features) - IMPLEMENTED_FEATURES)
        if unknown:
            raise _error(
                "required-feature-unknown",
                f"required feature '{unknown[0]}' is not implemented by this reader.",
            )
        if attributes.resolved_element_type == SPECTRAL_TENSOR:
            if attributes.producer_kind != "neko":
                raise _error(
                    "producer-kind",
                    "spectral tensor elements require producer_kind 'neko'.",
                )
        elif attributes.producer_kind != "openfoam":
            raise _error(
                "producer-kind", "one_point elements require producer_kind 'openfoam'."
            )
        formulation = FORMULATIONS[attributes.source_kind]
        for name in (
            "equation_form",
            "unknown_kind",
            "source_units",
            "window_application",
        ):
            expected = getattr(formulation, name)
            actual = getattr(attributes, name)
            if actual != expected:
                if name == "source_units":
                    raise _error(
                        "source-units",
                        f"source_units must be exactly '{expected}' for source_kind "
                        f"'{attributes.source_kind}'.",
                    )
                raise _error(
                    "formulation-semantics",
                    f"{name} does not match source_kind '{attributes.source_kind}'.",
                )
        if attributes.derivative_locus != DERIVATIVE_LOCUS:
            raise _error(
                "derivative-locus",
                "derivative_locus must be exactly 'producer_native_discretization'.",
            )
        if int(attributes.expected_dynamic_steps) < 1:
            raise _error(
                "expected-step-count", "expected_dynamic_steps must be a positive int64."
            )
        for name in ("source_dt", "time_origin", "fixed_dt_tolerance", "rho0", "c0"):
            value = getattr(attributes, name)
            if not isinstance(value, (float, np.floating)) or not np.isfinite(value):
                raise _error(
                    "attribute-type", f"attribute '{name}' must be a finite float64."
                )
        if attributes.source_dt <= 0.0:
            raise _error("source-dt", "source_dt must be finite and positive.")
        if attributes.fixed_dt_tolerance <= 0.0:
            raise _error(
                "fixed-dt-tolerance", "fixed_dt_tolerance must be finite and positive."
            )
        if attributes.rho0 <= 0.0 or attributes.c0 <= 0.0:
            raise _error("reference-state", "rho0 and c0 must be finite and positive.")
        if int(attributes.producer_rank_count) < 1:
            raise _error("producer-ranks", "producer_rank_count must be positive.")
        if int(attributes.spatial_dimension) != 3 or attributes.float_type != "float64":
            raise _error(
                "numeric-model",
                "spatial_dimension and float_type must be exactly 3 and 'float64'.",
            )
        dimensions = (
            int(attributes.nel_global),
            int(attributes.lx),
            int(attributes.ly),
            int(attributes.lz),
        )
        if dimensions[0] < 1:
            raise _error("dimension", "nel_global must be positive.")
        if attributes.resolved_element_type == ONE_POINT:
            if dimensions[1:] != (1, 1, 1):
                raise _error(
                    "dimension", "one_point elements require lx=ly=lz=1 exactly."
                )
        else:
            if min(dimensions[1:]) < 2:
                raise _error(
                    "dimension",
                    "spectral tensor elements require lx=ly=lz>=2.",
                )
            if not (dimensions[1] == dimensions[2] == dimensions[3]):
                raise _error(
                    "dimension", "spectral tensor elements require lx=ly=lz."
                )
        expected_nq = math.prod(dimensions)
        if int(attributes.nq_global) != expected_nq:
            raise _error(
                "dimension",
                "nq_global must equal nel_global*lx*ly*lz exactly.",
            )
        if attributes.layout_order != LAYOUT_ORDER:
            raise _error(
                "layout-order", "layout_order must be exactly 'element_gid,k,j,i'."
            )
        if int(attributes.region_count) < 1 or attributes.region_policy != REGION_POLICY:
            raise _error(
                "region-policy",
                "region_count must be positive and region_policy must be exactly "
                "'complete-element-fully-inside'.",
            )
        for name in ("mesh_fingerprint", "window_fingerprint"):
            value = getattr(attributes, name)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise _error(
                    "fingerprint-format",
                    f"{name} must be a lowercase SHA-256 hexadecimal string.",
                )
        if not attributes.derivative_scheme or not attributes.temporal_derivative_scheme:
            raise _error(
                "derivative-provenance", "derivative_scheme and temporal_derivative_scheme must be nonempty."
            )
        if attributes.source_kind == LIGHTHILL and attributes.derivative_scheme == "none":
            raise _error(
                "derivative-provenance",
                "derivative_scheme cannot be 'none' for the Lighthill equation.",
            )
        if (
            attributes.source_kind == PCWE_NONCONVECTIVE
            and attributes.temporal_derivative_scheme == "none"
        ):
            raise _error(
                "derivative-provenance",
                "temporal_derivative_scheme cannot be 'none' for the PCWE equation.",
            )

    def _validate_static(
        self, attributes: VolumeSourceAttributes, static: VolumeStaticData
    ) -> None:
        nel = int(attributes.nel_global)
        lx, ly, lz = int(attributes.lx), int(attributes.ly), int(attributes.lz)
        tensor_shape = (nel, lz, ly, lx)
        region_count = int(attributes.region_count)
        _require_array("element_gid", static.element_gid, "int64", (nel,))
        _require_array("point_gid", static.point_gid, "int64", tensor_shape)
        for name in ("x", "y", "z", "w_jacobian", "window_value"):
            _require_array(name, getattr(static, name), "float64", tensor_shape)
        _require_array("region_type", static.region_type, "int32", (region_count,))
        _require_array("region_id", static.region_id, "int32", (region_count,))
        for name in ("box_min", "box_max", "sphere_center", "window_core", "window_width"):
            _require_array(name, getattr(static, name), "float64", (region_count, 3))
        _require_array("sphere_radius", static.sphere_radius, "float64", (region_count,))
        _require_array(
            "region_element_offsets",
            static.region_element_offsets,
            "int64",
            (region_count + 1,),
        )
        membership_count = int(static.region_element_offsets[-1])
        _require_array(
            "region_element_gid",
            static.region_element_gid,
            "int64",
            (membership_count,),
        )
        _require_array(
            "derivative_stencil_layers",
            static.derivative_stencil_layers,
            "int32",
            (3,),
        )

        if np.any(static.element_gid < 0) or not np.all(np.diff(static.element_gid) > 0):
            raise _error(
                "element-id", "element_gid must be strictly increasing, nonnegative, and unique."
            )
        flat_point_ids = static.point_gid.reshape(-1)
        if np.any(flat_point_ids < 0) or np.unique(flat_point_ids).size != flat_point_ids.size:
            raise _error("point-id", "point_gid values must be nonnegative and globally unique.")
        for name in ("x", "y", "z", "window_value"):
            if not np.all(np.isfinite(getattr(static, name))):
                raise _error("static-nonfinite", f"variable '{name}' must contain only finite values.")
        if not np.all(np.isfinite(static.w_jacobian)) or np.any(static.w_jacobian <= 0.0):
            raise _error(
                "quadrature-weight",
                "w_jacobian must contain finite, strictly positive physical weights.",
            )
        if attributes.resolved_element_type == SPECTRAL_TENSOR:
            _validate_positive_orientation(static)
        if np.any(static.window_value < 0.0) or np.any(static.window_value > 1.0):
            raise _error("window-range", "window_value must contain finite values in [0,1].")
        if not np.all(np.isin(static.region_type, (REGION_BOX, REGION_SPHERE))):
            raise _error(
                "region-type", "region_type contains a value other than 1=box or 2=sphere."
            )
        if not np.all(np.diff(static.region_id) > 0):
            raise _error("region-id", "region_id must be strictly increasing and stable.")
        offsets = static.region_element_offsets
        if offsets[0] != 0 or np.any(np.diff(offsets) < 0):
            raise _error(
                "region-membership", "region_element_offsets must be monotone and start at zero."
            )
        if np.any(static.derivative_stencil_layers < 0):
            raise _error(
                "window-halo", "derivative_stencil_layers must be nonnegative."
            )
        if not np.all(np.isfinite(static.window_core)) or not np.all(
            np.isfinite(static.window_width)
        ):
            raise _error(
                "region-window", "window_core and window_width must contain finite values."
            )
        if np.any(static.window_core < 0.0) or np.any(static.window_width <= 0.0):
            raise _error(
                "region-window", "window_core must be nonnegative and window_width positive."
            )

        listed_union: set[int] = set()
        gid_to_index = {int(gid): index for index, gid in enumerate(static.element_gid)}
        tolerance = 256.0 * np.finfo(np.float64).eps
        for region in range(region_count):
            start, stop = int(offsets[region]), int(offsets[region + 1])
            listed = static.region_element_gid[start:stop]
            if listed.size == 0 or np.any(np.diff(listed) <= 0):
                raise _error(
                    "region-membership",
                    "each region_element_gid list must be nonempty, sorted, and unique.",
                )
            if any(int(gid) not in gid_to_index for gid in listed):
                raise _error(
                    "region-membership",
                    "region_element_gid contains an element absent from element_gid.",
                )
            listed_union.update(int(gid) for gid in listed)
            region_type = int(static.region_type[region])
            if region_type == REGION_BOX:
                if not np.all(np.isfinite(static.box_min[region])) or not np.all(
                    np.isfinite(static.box_max[region])
                ):
                    raise _error("region-box", "box corners must be finite for box regions.")
                if np.any(static.box_min[region] >= static.box_max[region]):
                    raise _error("region-box", "box_min must be strictly below box_max.")
                if not np.all(_canonical_nan_mask(static.sphere_center[region])) or not bool(
                    _canonical_nan_mask(static.sphere_radius[region])
                ):
                    raise _error(
                        "region-canonical-nan",
                        "sphere metadata for box regions must use canonical float64 NaNs.",
                    )
                half_extent = 0.5 * (static.box_max[region] - static.box_min[region])
                if np.any(static.window_core[region] + static.window_width[region] > half_extent):
                    raise _error(
                        "region-window",
                        "box half-Hann transition must lie entirely inside the box.",
                    )
                for gid in listed:
                    element = gid_to_index[int(gid)]
                    inside = np.ones(tensor_shape[1:], dtype=bool)
                    for axis, coordinate in enumerate((static.x, static.y, static.z)):
                        scale = max(1.0, abs(float(static.box_min[region, axis])), abs(float(static.box_max[region, axis])))
                        inside &= coordinate[element] >= static.box_min[region, axis] - tolerance * scale
                        inside &= coordinate[element] <= static.box_max[region, axis] + tolerance * scale
                    if not np.all(inside):
                        raise _error(
                            "region-containment",
                            "every listed box element must be completely inside its analytic primitive.",
                        )
            else:
                if not np.all(_canonical_nan_mask(static.box_min[region])) or not np.all(
                    _canonical_nan_mask(static.box_max[region])
                ):
                    raise _error(
                        "region-canonical-nan",
                        "box metadata for sphere regions must use canonical float64 NaNs.",
                    )
                if not np.all(np.isfinite(static.sphere_center[region])) or not np.isfinite(
                    static.sphere_radius[region]
                ) or static.sphere_radius[region] <= 0.0:
                    raise _error(
                        "region-sphere", "sphere center must be finite and radius positive."
                    )
                if not np.array_equal(
                    static.window_core[region],
                    np.repeat(static.window_core[region, 0], 3),
                ) or not np.array_equal(
                    static.window_width[region],
                    np.repeat(static.window_width[region, 0], 3),
                ):
                    raise _error(
                        "region-window",
                        "sphere window_core and window_width rows must repeat one radial value.",
                    )
                if (
                    static.window_core[region, 0] + static.window_width[region, 0]
                    > static.sphere_radius[region]
                ):
                    raise _error(
                        "region-window",
                        "sphere half-Hann transition must lie entirely inside the sphere.",
                    )
                center = static.sphere_center[region]
                for gid in listed:
                    element = gid_to_index[int(gid)]
                    distance = np.sqrt(
                        (static.x[element] - center[0]) ** 2
                        + (static.y[element] - center[1]) ** 2
                        + (static.z[element] - center[2]) ** 2
                    )
                    scale = max(1.0, float(static.sphere_radius[region]))
                    if np.any(distance > static.sphere_radius[region] + tolerance * scale):
                        raise _error(
                            "region-containment",
                            "every listed sphere element must be completely inside its analytic primitive.",
                        )
        if listed_union != set(gid_to_index):
            raise _error(
                "region-membership",
                "the union of region_element_gid lists must equal element_gid exactly.",
            )

        region_values = region_window_values(static)
        for region in range(region_count):
            start, stop = int(offsets[region]), int(offsets[region + 1])
            indices = [gid_to_index[int(gid)] for gid in static.region_element_gid[start:stop]]
            if not np.any(region_values[region, indices] > 0.0):
                raise _error(
                    "region-core", "containment/halo erosion must not remove a requested region core."
                )
        reconstructed = combined_window_value(region_values)
        if not np.allclose(
            static.window_value,
            reconstructed,
            rtol=256.0 * np.finfo(np.float64).eps,
            atol=256.0 * np.finfo(np.float64).eps,
        ):
            raise _error(
                "window-value", "window_value does not match the immutable analytic region parameters."
            )
        if attributes.resolved_element_type == SPECTRAL_TENSOR:
            _validate_boundary_and_halo(static, reconstructed)
        # Compare the mesh and window fingerprints
        actual_mesh_hash = mesh_fingerprint(static, lx, ly, lz)
        if actual_mesh_hash != attributes.mesh_fingerprint:
            raise _error(
                "mesh-fingerprint", "mesh_fingerprint does not match the static mesh."
            )
        actual_window_hash = window_fingerprint(static)
        if actual_window_hash != attributes.window_fingerprint:
            raise _error(
                "window-fingerprint",
                "window_fingerprint does not match the region windows.",
            )

    def _validate_header_common(self, header: VolumeRecordHeader) -> None:
        assert self.setup is not None
        attributes = self.setup.attributes
        if header.record_kind not in (int(RecordKind.DYNAMIC), int(RecordKind.END)):
            raise _error("record-kind", "record_kind must be 1=DYNAMIC or 2=END.")
        if not np.isfinite(header.time) or not np.isfinite(header.source_dt):
            raise _error("header-nonfinite", "step_real must contain only finite values.")
        if np.float64(header.source_dt).view(np.uint64) != np.float64(
            attributes.source_dt
        ).view(np.uint64):
            raise _error(
                "header-source-dt", "every record source_dt must match the immutable source_dt bit-for-bit."
            )
        expected_time = float(attributes.time_origin) + int(header.sequence_index) * float(
            attributes.source_dt
        )
        tolerance = float(attributes.fixed_dt_tolerance) * max(
            1.0, abs(expected_time), abs(float(attributes.source_dt))
        )
        if abs(float(header.time) - expected_time) > tolerance:
            raise _error(
                "header-cadence", "record time does not match time_origin+sequence_index*source_dt."
            )

    def _present_dynamic_variables(self, record: VolumeDynamicRecord) -> frozenset[str]:
        if record.present_variables is not None:
            return frozenset(record.present_variables)
        present = set(DYNAMIC_COMMON_VARIABLES)
        if record.lighthill_h is not None:
            present.add("lighthill_h")
        if record.element_integral_h is not None:
            present.add("element_integral_h")
        for name in ALL_GRADIENT_VARIABLES:
            if getattr(record, name) is not None:
                present.add(name)
        return frozenset(present)

    def _validate_gradient_presence(
        self,
        present: Iterable[str],
        *,
        sequence_index: int,
    ) -> bool:
        """
        A step has either all gradient arrays of its source kind or none, like the first dynamic step.
        """

        assert self.setup is not None
        attributes = self.setup.attributes
        present_names = set(present) & set(ALL_GRADIENT_VARIABLES)
        expected_names = set(gradient_variables(attributes.source_kind))
        forbidden = sorted(present_names - expected_names)
        if forbidden:
            raise _error(
                "cross-kind-field",
                f"variable '{forbidden[0]}' is forbidden for source_kind "
                f"'{attributes.source_kind}'.",
            )
        if present_names and int(attributes.contract_minor) < 1:
            raise _error(
                "gradient-version",
                "gradient variables require minor version 1 or newer, "
                f"got {int(attributes.contract_minor)}.",
            )
        if present_names and attributes.resolved_element_type != ONE_POINT:
            raise _error(
                "gradient-element-type",
                "gradient variables require element_type 'one_point'.",
            )
        if present_names != expected_names and present_names:
            missing = sorted(expected_names - present_names)
            raise _error(
                "gradient-atomicity",
                f"gradient variables for source_kind '{attributes.source_kind}' must "
                f"be all present or all absent, missing '{missing[0]}'.",
            )
        gradients_present = bool(present_names)
        if (
            self._gradient_step_presence is not None
            and gradients_present != self._gradient_step_presence
        ):
            raise _error(
                "gradient-presence",
                "gradient variables are not in every dynamic record, "
                "presence changes at "
                f"sequence_index {int(sequence_index)}.",
            )
        return gradients_present

    def validate_dynamic(self, record: VolumeDynamicRecord) -> VolumeDynamicRecord:
        """
        Validates one dynamic step (sequence, variables, element_crc64, element integrals, window zeros and, for Lighthill, the Crighton sums).
        """
        if self.setup is None:
            raise _error("missing-setup", "the static setup record must precede dynamic records.")
        attributes = self.setup.attributes
        header = record.header
        self._validate_header_common(header)
        if header.record_kind != int(RecordKind.DYNAMIC):
            raise _error("record-kind", "a dynamic payload requires record_kind=1.")
        expected_steps = int(attributes.expected_dynamic_steps)
        if self.ended or self.next_sequence >= expected_steps:
            raise _error(
                "late-dynamic", "a dynamic record after expected_dynamic_steps is fatal."
            )
        if header.sequence_index < self.next_sequence:
            raise _error(
                "duplicate-sequence",
                f"duplicate dynamic sequence_index {header.sequence_index}, expected {self.next_sequence}.",
            )
        if header.sequence_index > self.next_sequence:
            raise _error(
                "sequence-gap",
                f"dynamic sequence gap: expected {self.next_sequence}, got {header.sequence_index}.",
            )
        if header.producer_step < 0 or header.producer_step <= self.last_producer_step:
            raise _error(
                "producer-step", "dynamic producer_step must be nonnegative and strictly increasing."
            )
        present = self._present_dynamic_variables(record)
        changed_static = sorted(set(present) & set(STATIC_VARIABLES))
        if changed_static:
            raise _error(
                "changing-static-data",
                f"dynamic record must not redefine static variable '{changed_static[0]}'.",
            )
        source_kind = attributes.source_kind
        if source_kind == PCWE_NONCONVECTIVE:
            forbidden = sorted(set(present) & set(LIGHTHILL_VARIABLES))
            if forbidden:
                raise _error(
                    "cross-kind-field",
                    f"variable '{forbidden[0]}' is forbidden for source_kind "
                    "'pcwe_nonconvective_potential_rhs'.",
                )
        gradients_present = self._validate_gradient_presence(
            present, sequence_index=header.sequence_index
        )
        required = set(DYNAMIC_COMMON_VARIABLES)
        if source_kind == LIGHTHILL:
            required.update(LIGHTHILL_VARIABLES)
        missing = sorted(required - set(present))
        if missing:
            raise _error(
                "missing-variable", f"dynamic record is missing mandatory variable '{missing[0]}'."
            )
        allowed = required | (
            set(gradient_variables(source_kind)) if gradients_present else set()
        )
        unexpected = sorted(set(present) - allowed)
        if unexpected:
            raise _error(
                "unexpected-variable", f"dynamic record contains forbidden variable '{unexpected[0]}'."
            )

        shape = (
            int(attributes.nel_global),
            int(attributes.lz),
            int(attributes.ly),
            int(attributes.lx),
        )
        source = _require_array("source", record.source, "float64", shape)
        integrals = _require_array(
            "element_integral_source",
            record.element_integral_source,
            "float64",
            (shape[0],),
        )
        checksums = _require_array(
            "element_crc64", record.element_crc64, "uint64", (shape[0],)
        )
        lighthill_h = None
        integral_h = None
        if source_kind == LIGHTHILL:
            if record.lighthill_h is None or record.element_integral_h is None:
                raise _error(
                    "missing-variable",
                    "Lighthill dynamic records require lighthill_h and element_integral_h.",
                )
            lighthill_h = _require_array(
                "lighthill_h", record.lighthill_h, "float64", (*shape, 3)
            )
            integral_h = _require_array(
                "element_integral_h",
                record.element_integral_h,
                "float64",
                (shape[0], 3),
            )
        gradient_arrays: dict[str, np.ndarray] = {}
        if gradients_present:
            for name in gradient_variables(source_kind):
                value = getattr(record, name)
                if value is None:
                    raise _error(
                        "missing-variable",
                        f"dynamic record is missing gradient payload '{name}'.",
                    )
                gradient_arrays[name] = _require_array(
                    name, value, "float64", (shape[0], 3)
                )
        for name, value in (
            ("source", source),
            ("element_integral_source", integrals),
            ("lighthill_h", lighthill_h),
            ("element_integral_h", integral_h),
            *tuple(gradient_arrays.items()),
        ):
            if value is not None and not np.all(np.isfinite(value)):
                raise _error(
                    "dynamic-nonfinite", f"dynamic variable '{name}' must contain only finite values."
                )

        expected_crc = element_crc64(
            source_kind,
            source,
            integrals,
            lighthill_h=lighthill_h,
            element_integral_h=integral_h,
            **gradient_arrays,
        )
        mismatch = np.flatnonzero(checksums != expected_crc)
        if mismatch.size:
            raise _error(
                "element-crc64",
                f"element_crc64 mismatch for element_gid "
                f"{int(self.setup.static.element_gid[int(mismatch[0])])}.",
            )

        weights = self.setup.static.w_jacobian
        contributions = weights * source
        recomputed = np.sum(contributions.reshape(shape[0], -1), axis=1, dtype=np.float64)
        self._validate_integrals(
            "element_integral_source", recomputed, integrals, contributions.reshape(shape[0], -1)
        )
        h_contributions = None
        if lighthill_h is not None and integral_h is not None:
            h_contributions = weights[..., None] * lighthill_h
            recomputed_h = np.sum(
                h_contributions.reshape(shape[0], -1, 3), axis=1, dtype=np.float64
            )
            self._validate_integrals(
                "element_integral_h",
                recomputed_h,
                integral_h,
                h_contributions.reshape(shape[0], -1, 3),
            )

        zero_mask = self.setup.static.window_value == 0.0
        if np.any(source[zero_mask] != 0.0) or (
            lighthill_h is not None and np.any(lighthill_h[zero_mask] != 0.0)
        ):
            raise _error(
                "dynamic-window-boundary",
                "formulation fields must be exactly zero wherever window_value is zero.",
            )
        if source_kind == LIGHTHILL:
            assert h_contributions is not None
            self._validate_crighton(contributions, h_contributions)

        if self._gradient_step_presence is None:
            self._gradient_step_presence = gradients_present
        self.next_sequence += 1
        self.last_producer_step = int(header.producer_step)
        return record

    def _validate_integrals(
        self,
        name: str,
        recomputed: np.ndarray,
        advertised: np.ndarray,
        contributions: np.ndarray,
    ) -> None:
        scale = np.sum(np.abs(contributions), axis=1, dtype=np.float64)
        if scale.ndim < advertised.ndim:
            scale = np.expand_dims(scale, axis=-1)
        tolerance = 64.0 * np.finfo(np.float64).eps * scale
        mismatch = np.argwhere(np.abs(recomputed - advertised) > tolerance)
        if mismatch.size:
            element = int(mismatch[0, 0])
            assert self.setup is not None
            raise _error(
                "element-integral",
                f"{name} mismatch for element_gid "
                f"{int(self.setup.static.element_gid[element])}.",
            )

    def _validate_crighton(
        self, source_contributions: np.ndarray, h_contributions: np.ndarray
    ) -> None:
        """
        Crighton zero sums of the source and lighthill_h contributions, globally and for every independently damped region.
        """
        source_abs = float(np.sum(np.abs(source_contributions), dtype=np.float64))
        h_abs = np.sum(np.abs(h_contributions), axis=(0, 1, 2, 3), dtype=np.float64)
        if self._source_characteristic_scale is None and source_abs > 0.0:
            self._source_characteristic_scale = source_abs
        if self._h_characteristic_scale is None and np.any(h_abs > 0.0):
            self._h_characteristic_scale = np.asarray(h_abs, dtype=np.float64)
        source_scale = max(
            source_abs,
            0.0 if self._source_characteristic_scale is None else self._source_characteristic_scale,
            self.lighthill_source_integral_floor,
        )
        h_characteristic = (
            np.zeros(3, dtype=np.float64)
            if self._h_characteristic_scale is None
            else self._h_characteristic_scale
        )
        h_scale = np.maximum.reduce(
            (
                h_abs,
                h_characteristic,
                np.full(3, self.lighthill_h_integral_floor),
            )
        )
        eps_factor = 64.0 * np.finfo(np.float64).eps
        source_residual = float(np.sum(source_contributions, dtype=np.float64))
        h_residual = np.sum(h_contributions, axis=(0, 1, 2, 3), dtype=np.float64)
        if abs(source_residual) > eps_factor * source_scale:
            raise _error(
                "crighton-mass", "Lighthill source fails the global Crighton mass-zero check."
            )
        if np.any(np.abs(h_residual) > eps_factor * h_scale):
            raise _error(
                "crighton-momentum",
                "Lighthill lighthill_h fails the global Crighton momentum-zero check.",
            )
        assert self._region_weights is not None and self._independent_regions is not None
        weights = self._region_weights
        for region in self._independent_regions:
            source_region = source_contributions * weights[region]
            h_region = h_contributions * weights[region, ..., None]
            source_region_abs = float(np.sum(np.abs(source_region), dtype=np.float64))
            h_region_abs = np.sum(np.abs(h_region), axis=(0, 1, 2, 3), dtype=np.float64)
            source_region_residual = float(np.sum(source_region, dtype=np.float64))
            h_region_residual = np.sum(h_region, axis=(0, 1, 2, 3), dtype=np.float64)
            if abs(source_region_residual) > eps_factor * max(
                source_region_abs, self.lighthill_source_integral_floor
            ) or np.any(
                np.abs(h_region_residual)
                > eps_factor
                * np.maximum(h_region_abs, self.lighthill_h_integral_floor)
            ):
                assert self.setup is not None
                raise _error(
                    "crighton-region",
                    "Lighthill source fails the independently damped-region Crighton check "
                    f"for region_id {int(self.setup.static.region_id[region])}.",
                )

    def validate_end(
        self,
        header: VolumeRecordHeader,
        present_variables: Iterable[str],
    ) -> VolumeEndRecord:
        """
        The END step has producer_step -1, holds only step_int and step_real and comes after expected_dynamic_steps dynamic steps.
        """
        if self.setup is None:
            raise _error("missing-setup", "the static setup record must precede END.")
        self._validate_header_common(header)
        if header.record_kind != int(RecordKind.END):
            raise _error("record-kind", "an END record requires record_kind=2.")
        if header.producer_step != -1:
            raise _error("end-producer-step", "END producer_step must be exactly -1.")
        dynamic_present = sorted(
            set(present_variables)
            - {"step_int", "step_real"}
        )
        if dynamic_present:
            raise _error(
                "end-payload",
                f"END must be metadata-only. Variable '{dynamic_present[0]}' is forbidden.",
            )
        expected = int(self.setup.attributes.expected_dynamic_steps)
        if header.sequence_index < expected or self.next_sequence < expected:
            raise _error(
                "early-end",
                f"END arrived before {expected} dynamic records were accepted.",
            )
        if header.sequence_index > expected:
            raise _error(
                "late-end",
                f"END sequence_index must equal expected_dynamic_steps {expected}.",
            )
        if self.ended:
            raise _error("duplicate-end", "the file must contain exactly one END step.")
        self.ended = True
        return VolumeEndRecord(header=header, present_variables=frozenset(present_variables))

    def finish(self) -> None:
        if not self.ended:
            raise _error(
                "missing-end", "the file ends without the END step."
            )

