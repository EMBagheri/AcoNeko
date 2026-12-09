"""
Reads and checks the YAML case file of aconeko-interpolate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ..config import REQUIRED, ConfigError, read_keys, read_yaml_file
from .data import AcousticMeshConfig, InterpolationCase, InterpolationConfig, ResamplingConfig, StructuredMeshConfig

_ROOT = {"source", "output", "acoustic_mesh", "interpolation", "resampling", "fade_in_s"}


class CaseLoader:
    """
    A class to read the YAML case file into an InterpolationCase.
    Paths in the file are relative to its directory.

    Parameters
    ----------
    case_file : str or Path
        YAML case file.
    """

    def __init__(self, case_file: str | Path):
        self.case_file = Path(case_file).resolve()

    @classmethod
    def load(cls, case_file: str | Path):
        return cls(case_file).read()

    def read(self):
        """
        Reads the case file and checks its keys and values.

        Returns
        -------
        InterpolationCase
            Paths, acoustic mesh, quadrature orders, projection settings, floors, resampling and fade-in.
        """

        raw = read_yaml_file(self.case_file)
        unknown = sorted(set(raw) - _ROOT)
        if unknown:
            raise ConfigError(f"Unknown top-level config section(s): {unknown}")
        for key in ("source", "output"):
            if raw.get(key) is None:
                raise ConfigError(f"Missing required value '{key}'.")
        if raw.get("acoustic_mesh") is None:
            raise ConfigError("Missing required section 'acoustic_mesh'.")
        return InterpolationCase(
            source=self._path(raw["source"], "source"),
            output=self._path(raw["output"], "output"),
            acoustic_mesh=self._parse_acoustic_mesh(raw["acoustic_mesh"]),
            interpolation=self._parse_interpolation(raw.get("interpolation", {})),
            resampling=None if "resampling" not in raw else self._parse_resampling(raw["resampling"]),
            fade_in_s=_optional(raw, "fade_in_s", lambda value, name: _number(value, name, inclusive=True), 0.0),
        )

    def _parse_acoustic_mesh(self, raw: Any):
        read_keys(raw, "acoustic_mesh", {"file": None, "structured": None})
        # Acoustic mesh from a CFS file or structured
        if len(raw) != 1:
            raise ConfigError("acoustic_mesh must hold exactly one of 'file' and 'structured'.")
        if "file" in raw:
            return AcousticMeshConfig(file=self._path(raw["file"], "acoustic_mesh.file"), structured=None)
        return AcousticMeshConfig(file=None, structured=self._parse_structured(raw["structured"]))

    def _parse_structured(self, raw: Any):
        label = "acoustic_mesh.structured"
        mesh = read_keys(raw, label, {
            "source_min_m": (_point, REQUIRED),
            "source_max_m": (_point, REQUIRED),
            "margins_m": (lambda value, name: _vector(value, name, 6, positive=True), REQUIRED),
            "pml_thickness_m": (lambda value, name: _vector(value, name, 6, positive=True), REQUIRED),
            "core_spacing_m": (lambda value, name: _vector(value, name, 3, positive=True), REQUIRED),
            "highest_frequency_hz": (_number, REQUIRED),
            "minimum_sound_speed_m_s": (_number, REQUIRED),
            "points_per_wavelength": (_number, REQUIRED),
            "grading_cap": (_at_least_one, REQUIRED),
            "grading_growth": None,
        })
        if any(low >= high for low, high in zip(mesh["source_min_m"], mesh["source_max_m"])):
            raise ConfigError(f"{label}.source_min_m must be strictly below source_max_m.")
        growth = _optional(raw, "grading_growth", _at_least_one, mesh["grading_cap"], label)
        if growth > mesh["grading_cap"]:
            raise ConfigError(f"{label}.grading_growth must lie in [1, grading_cap].")
        return StructuredMeshConfig(
            source_min=mesh["source_min_m"],
            source_max=mesh["source_max_m"],
            margins=mesh["margins_m"],
            pml=mesh["pml_thickness_m"],
            f_max=mesh["highest_frequency_hz"],
            c_min=mesh["minimum_sound_speed_m_s"],
            points_per_wavelength=mesh["points_per_wavelength"],
            core_spacing=mesh["core_spacing_m"],
            grading_cap=mesh["grading_cap"],
            grading_growth=growth,
        )

    def _parse_interpolation(self, raw: Any):
        interpolation = read_keys(raw, "interpolation", {
            "quadrature_orders": (_quadrature_orders, [2, 3, 4]),
            "source_integral_floor": (_number, 1.0e-24),
            "h_integral_floor": None,
            "svd_relative_cutoff": (_number, 1.0e-12),
            "correction_quality_limit": (_number, 4.0),
            "correction_reference_floor": (_number, 1.0e-30),
            "moment_floor": (_number, 1.0e-30),
        })
        interpolation["h_integral_floor"] = _optional(raw, "h_integral_floor", _number, None, "interpolation")
        return InterpolationConfig(**interpolation)

    def _parse_resampling(self, raw: Any):
        resampling = read_keys(raw, "resampling", {
            "acoustic_dt_s": (_number, REQUIRED),
            "highest_frequency_of_interest_hz": None,
            "acoustic_mesh_band_hz": None,
            "producer_resolved_band_hz": None,
            "transition_hz": (_number, REQUIRED),
            "attenuation_db": (_number, 80.0),
            "max_rational_denominator": (lambda value, name: _integer(value, name, minimum=1), 4096),
        })
        for band in ("highest_frequency_of_interest_hz", "acoustic_mesh_band_hz", "producer_resolved_band_hz"):
            resampling[band] = _optional(raw, band, _number, None, "resampling")
        return ResamplingConfig(**resampling)

    def _path(self, value: Any, label: str) -> Path:
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{label} must be a non-empty path.")
        return (self.case_file.parent / value).resolve()


def _optional(raw: dict[str, Any], key: str, check, default, parent: str | None = None):
    """
    Returns the checked value of an optional key, the default if the key is not given.
    """

    name = key if parent is None else f"{parent}.{key}"
    return default if key not in raw else check(raw[key], name)


def _number(value: Any, label: str, *, minimum: float = 0.0, inclusive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{label} must be a finite number.")
    if value < minimum or (value == minimum and not inclusive):
        relation = ">=" if inclusive else ">"
        raise ConfigError(f"{label} must be {relation} {minimum}.")
    return float(value)


def _at_least_one(value: Any, label: str) -> float:
    return _number(value, label, minimum=1.0, inclusive=True)


def _integer(value: Any, label: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"{label} must be an integer >= {minimum}.")
    return int(value)


def _vector(value: Any, label: str, length: int, *, positive: bool) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ConfigError(f"{label} must be a list of {length} numbers.")
    if positive:
        return tuple(_number(item, label) for item in value)
    result = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item):
            raise ConfigError(f"{label} must be a list of {length} finite numbers.")
        result.append(float(item))
    return tuple(result)


def _point(value: Any, label: str) -> tuple[float, ...]:
    return _vector(value, label, 3, positive=False)


def _quadrature_orders(value: Any, label: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{label} must be a non-empty list of integers.")
    orders = tuple(_integer(item, label, minimum=1) for item in value)
    if any(right <= left for left, right in zip(orders, orders[1:])):
        raise ConfigError(f"{label} must be strictly increasing.")
    return orders
