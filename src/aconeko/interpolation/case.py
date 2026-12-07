"""
Reads and checks the YAML case file of aconeko-interpolate.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import yaml

from .engine import ResamplingConfig
from .mesh import StructuredMeshConfig
from .projection import ProjectionConfig


DEFAULT_QUADRATURE_ORDERS = (2, 3, 4)
DEFAULT_INTEGRAL_FLOOR = 1.0e-24
DEFAULT_ATTENUATION_DB = 80.0
DEFAULT_MAX_RATIONAL_DENOMINATOR = 4096

_ROOT = {"source", "output", "acoustic_mesh", "interpolation", "resampling", "fade_in_s"}
_ROOT_REQUIRED = {"source", "output", "acoustic_mesh"}
_STRUCTURED = {
    "source_min_m",
    "source_max_m",
    "margins_m",
    "pml_thickness_m",
    "core_spacing_m",
    "highest_frequency_hz",
    "minimum_sound_speed_m_s",
    "points_per_wavelength",
    "grading_cap",
    "grading_growth",
}
_STRUCTURED_REQUIRED = _STRUCTURED - {"grading_growth"}
_INTERPOLATION = {
    "quadrature_orders",
    "source_integral_floor",
    "h_integral_floor",
    "svd_relative_cutoff",
    "correction_quality_limit",
    "correction_reference_floor",
    "moment_floor",
}
_RESAMPLING = {
    "acoustic_dt_s",
    "highest_frequency_of_interest_hz",
    "acoustic_mesh_band_hz",
    "producer_resolved_band_hz",
    "transition_hz",
    "attenuation_db",
    "max_rational_denominator",
}
_RESAMPLING_REQUIRED = {"acoustic_dt_s", "transition_hz"}


class CaseError(ValueError):
    """
    Error in the case file.
    """


@dataclass(frozen=True)
class InterpolationCase:
    """
    Checked settings of one interpolation case.
    """
    source: Path
    output: Path
    mesh_file: Path | None
    structured_mesh: StructuredMeshConfig | None
    quadrature_orders: tuple[int, ...]
    projection: ProjectionConfig
    source_integral_floor: float
    h_integral_floor: float | None
    resampling: ResamplingConfig | None
    fade_in_s: float


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CaseError(f"{label} must be a mapping.")
    return value


def _keys(value: dict[str, Any], label: str, allowed: set[str], required: set[str]) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise CaseError(f"unknown key(s) in {label}: {unknown}, allowed: {sorted(allowed)}")
    missing = sorted(required - set(value))
    if missing:
        raise CaseError(f"missing key(s) in {label}: {missing}")


def _number(value: Any, label: str, *, minimum: float = 0.0, inclusive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CaseError(f"{label} must be a finite number.")
    if value < minimum or (value == minimum and not inclusive):
        relation = ">=" if inclusive else ">"
        raise CaseError(f"{label} must be {relation} {minimum}.")
    return float(value)


def _integer(value: Any, label: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise CaseError(f"{label} must be an integer >= {minimum}.")
    return int(value)


def _vector(value: Any, label: str, length: int, *, positive: bool) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise CaseError(f"{label} must be a list of {length} numbers.")
    if positive:
        return tuple(_number(item, label) for item in value)
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise CaseError(f"{label} must be a list of {length} finite numbers.")
        result.append(float(item))
    return tuple(result)


def _path(value: Any, label: str, base: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise CaseError(f"{label} must be a non-empty path.")
    return (base / value).resolve()


def _structured(raw: Any) -> StructuredMeshConfig:
    value = _mapping(raw, "acoustic_mesh.structured")
    _keys(value, "acoustic_mesh.structured", _STRUCTURED, _STRUCTURED_REQUIRED)
    label = "acoustic_mesh.structured."
    return StructuredMeshConfig(
        source_min=_vector(value["source_min_m"], label + "source_min_m", 3, positive=False),
        source_max=_vector(value["source_max_m"], label + "source_max_m", 3, positive=False),
        margins=_vector(value["margins_m"], label + "margins_m", 6, positive=True),
        pml=_vector(value["pml_thickness_m"], label + "pml_thickness_m", 6, positive=True),
        f_max=_number(value["highest_frequency_hz"], label + "highest_frequency_hz"),
        c_min=_number(value["minimum_sound_speed_m_s"], label + "minimum_sound_speed_m_s"),
        points_per_wavelength=_number(value["points_per_wavelength"], label + "points_per_wavelength"),
        core_spacing=_vector(value["core_spacing_m"], label + "core_spacing_m", 3, positive=True),
        grading_cap=_number(value["grading_cap"], label + "grading_cap", minimum=1.0, inclusive=True),
        grading_growth=(
            None
            if "grading_growth" not in value
            else _number(value["grading_growth"], label + "grading_growth", minimum=1.0, inclusive=True)
        ),
    )


def _resampling(raw: Any) -> ResamplingConfig:
    value = _mapping(raw, "resampling")
    _keys(value, "resampling", _RESAMPLING, _RESAMPLING_REQUIRED)

    def band(name: str) -> float | None:
        return None if name not in value else _number(value[name], f"resampling.{name}")

    return ResamplingConfig(
        acoustic_dt_s=_number(value["acoustic_dt_s"], "resampling.acoustic_dt_s"),
        highest_frequency_of_interest_hz=band("highest_frequency_of_interest_hz"),
        acoustic_mesh_band_hz=band("acoustic_mesh_band_hz"),
        producer_resolved_band_hz=band("producer_resolved_band_hz"),
        transition_hz=_number(value["transition_hz"], "resampling.transition_hz"),
        attenuation_db=_number(
            value.get("attenuation_db", DEFAULT_ATTENUATION_DB), "resampling.attenuation_db"
        ),
        max_rational_denominator=_integer(
            value.get("max_rational_denominator", DEFAULT_MAX_RATIONAL_DENOMINATOR),
            "resampling.max_rational_denominator",
            minimum=1,
        ),
    )


def load_case(path: str | Path) -> InterpolationCase:
    """
    Reads the case file and checks its keys and values.
    Paths in the file are relative to its directory.

    Parameters
    ----------
    path : str or Path
        YAML case file.

    Returns
    -------
    InterpolationCase
        Paths, acoustic mesh, quadrature orders, projection settings, floors, resampling and fade-in.
    """

    case_path = Path(path).resolve()
    try:
        with case_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise CaseError(f"{case_path} is not valid YAML: {exc}") from exc
    root = _mapping(raw, "the case file")
    _keys(root, "the case file", _ROOT, _ROOT_REQUIRED)
    base = case_path.parent

    # Acoustic mesh from a CFS file or structured
    mesh = _mapping(root["acoustic_mesh"], "acoustic_mesh")
    _keys(mesh, "acoustic_mesh", {"file", "structured"}, set())
    if len(mesh) != 1:
        raise CaseError("acoustic_mesh must hold exactly one of 'file' and 'structured'.")
    mesh_file = _path(mesh["file"], "acoustic_mesh.file", base) if "file" in mesh else None
    structured = _structured(mesh["structured"]) if "structured" in mesh else None

    # Quadrature orders and projection settings
    interpolation = _mapping(root.get("interpolation", {}), "interpolation")
    _keys(interpolation, "interpolation", _INTERPOLATION, set())
    orders_raw = interpolation.get("quadrature_orders", list(DEFAULT_QUADRATURE_ORDERS))
    if not isinstance(orders_raw, list) or not orders_raw:
        raise CaseError("interpolation.quadrature_orders must be a non-empty list of integers.")
    orders = tuple(_integer(item, "interpolation.quadrature_orders", minimum=1) for item in orders_raw)
    if any(right <= left for left, right in zip(orders, orders[1:])):
        raise CaseError("interpolation.quadrature_orders must be strictly increasing.")
    defaults = ProjectionConfig()
    projection = ProjectionConfig(
        svd_relative_cutoff=_number(
            interpolation.get("svd_relative_cutoff", defaults.svd_relative_cutoff),
            "interpolation.svd_relative_cutoff",
        ),
        correction_quality_limit=_number(
            interpolation.get("correction_quality_limit", defaults.correction_quality_limit),
            "interpolation.correction_quality_limit",
        ),
        correction_reference_floor=_number(
            interpolation.get("correction_reference_floor", defaults.correction_reference_floor),
            "interpolation.correction_reference_floor",
        ),
        moment_floor=_number(
            interpolation.get("moment_floor", defaults.moment_floor),
            "interpolation.moment_floor",
        ),
    )
    h_floor = (
        None
        if "h_integral_floor" not in interpolation
        else _number(interpolation["h_integral_floor"], "interpolation.h_integral_floor")
    )
    return InterpolationCase(
        source=_path(root["source"], "source", base),
        output=_path(root["output"], "output", base),
        mesh_file=mesh_file,
        structured_mesh=structured,
        quadrature_orders=orders,
        projection=projection,
        source_integral_floor=_number(
            interpolation.get("source_integral_floor", DEFAULT_INTEGRAL_FLOOR),
            "interpolation.source_integral_floor",
        ),
        h_integral_floor=h_floor,
        resampling=None if "resampling" not in root else _resampling(root["resampling"]),
        fade_in_s=(
            0.0
            if "fade_in_s" not in root
            else _number(root["fade_in_s"], "fade_in_s", inclusive=True)
        ),
    )
