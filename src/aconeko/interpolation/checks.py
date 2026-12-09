"""
Conservation checks for the filtered and interpolated source fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


EPS_FACTOR = 64.0 * np.finfo(np.float64).eps
NORMALIZED_RESIDUAL_LIMIT = 1.0e-12
CHECK_LABELS = {
    "filtered-element-integral": "filtered fields summed over each element against their element integrals",
    "per-cell-per-zone-mapping": "integral of each acoustic cell and region",
    "zone-reconstruction": "region loads added up against the total load",
    "native-crighton-mass": "zero source integral at the CFD points",
    "native-crighton-momentum": "zero lighthill_h integral at the CFD points",
    "native-crighton-region-mass": "zero source integral of each region at the CFD points",
    "native-crighton-region-momentum": "zero lighthill_h integral of each region at the CFD points",
    "mapped-crighton-mass": "zero source integral at the acoustic points",
    "mapped-crighton-momentum": "zero lighthill_h integral at the acoustic points",
    "mapped-crighton-region-mass": "zero source integral of each region at the acoustic points",
    "mapped-crighton-region-momentum": "zero lighthill_h integral of each region at the acoustic points",
}


@dataclass(frozen=True)
class CheckResult:
    """
    Stores the residuals, the tolerance and the scale of one check for the log.
    """
    check: str
    component: int | None
    region_id: int | None
    absolute_residual: float
    normalized_residual: float
    tolerance: float
    characteristic_scale: float
    physical_floor: float
    units: str
    passed: bool

    def log_line(self) -> str:
        component = "scalar" if self.component is None else str(self.component)
        region = "global" if self.region_id is None else str(self.region_id)
        return (
            f"check={self.check} component={component} region={region} "
            f"absolute_residual={self.absolute_residual:.17g} "
            f"normalized_residual={self.normalized_residual:.17g} "
            f"tolerance={self.tolerance:.17g} scale={self.characteristic_scale:.17g} "
            f"floor={self.physical_floor:.17g} units={self.units} passed={str(self.passed).lower()}"
        )


class ScaledRoundoffCheck:
    """
    A class to check that contributions sum to zero within roundoff.
    The scale is the largest of the absolute sum, the absolute sum of the first nonzero call and the floor.

    Parameters
    ----------
    physical_floor : float
        Smallest scale of the check.
    units : str
        Units of the contributions.
    """

    def __init__(self, physical_floor: float, units: str):
        self.physical_floor = float(physical_floor)
        self.units = units
        self.characteristic_scale: float | None = None

    def evaluate_zero(
        self,
        contributions: np.ndarray,
        *,
        check: str,
        component: int | None = None,
        region_id: int | None = None,
    ) -> CheckResult:
        values = np.ascontiguousarray(contributions, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"[check-nonfinite] {check} contributions contain nonfinite values")
        absolute_scale = float(np.sum(np.abs(values), dtype=np.float64))
        # Keep the scale of the first nonzero call
        if self.characteristic_scale is None and absolute_scale > 0.0:
            self.characteristic_scale = absolute_scale
        fixed = self.physical_floor if self.characteristic_scale is None else self.characteristic_scale
        scale = max(absolute_scale, fixed, self.physical_floor)
        residual = float(np.sum(values, dtype=np.float64))
        normalized = abs(residual) / scale
        tolerance = EPS_FACTOR * scale
        passed = abs(residual) <= tolerance and normalized <= NORMALIZED_RESIDUAL_LIMIT
        diagnostic = CheckResult(
            check,
            component,
            region_id,
            abs(residual),
            normalized,
            tolerance,
            float(fixed),
            self.physical_floor,
            self.units,
            passed,
        )
        if not passed:
            raise RuntimeError(f"[{check}] {diagnostic.log_line()}")
        return diagnostic


def filtered_integral_check(
    name: str,
    terms: np.ndarray,
    advertised: np.ndarray,
    element_gid: np.ndarray,
    *,
    physical_floor: float,
    units: str,
) -> tuple[CheckResult, ...]:
    """
    Checks the filtered element integrals against the filtered field summed over each element.

    Parameters
    ----------
    terms : ndarray
        w_jacobian times the filtered field, shape (nel, n_points) or (nel, n_points, 3).
    advertised : ndarray
        Filtered element integrals, shape (nel,) or (nel, 3).
    """

    actual = np.sum(terms, axis=1, dtype=np.float64)
    diagnostics: list[CheckResult] = []
    for index in np.ndindex(advertised.shape):
        element = index[0]
        component = index[1] if len(index) > 1 else None
        contribution = terms[element] if component is None else terms[element, :, component]
        scale = max(
            float(np.sum(np.abs(contribution), dtype=np.float64)),
            abs(float(advertised[index])),
            float(physical_floor),
        )
        residual = float(actual[index] - advertised[index])
        tolerance = EPS_FACTOR * scale
        diagnostic = CheckResult(
            "filtered-element-integral",
            component,
            int(element_gid[element]),
            abs(residual),
            abs(residual) / scale,
            tolerance,
            scale,
            float(physical_floor),
            units,
            abs(residual) <= tolerance,
        )
        diagnostics.append(diagnostic)
        if not diagnostic.passed:
            raise RuntimeError(
                f"[filtered-element-integral] filtered {name} disagrees with its filtered element integral for "
                f"element_gid={int(element_gid[element])} {diagnostic.log_line()}"
            )
    return tuple(diagnostics)


def mapping_check(
    corrected_moments: np.ndarray,
    native_moments: np.ndarray,
    region_ids: Sequence[int],
    *,
    physical_floor: float,
    units: str,
    contribution_scales: np.ndarray,
    characteristic_scales: np.ndarray,
) -> tuple[CheckResult, ...]:
    """
    Checks for every acoustic cell and region that the corrected moment equals the native moment.
    """

    actual = np.ascontiguousarray(corrected_moments, dtype=np.float64)
    expected = np.ascontiguousarray(native_moments, dtype=np.float64)
    if actual.shape != expected.shape or actual.ndim < 2:
        raise RuntimeError("[mapping-check] corrected and native moment arrays must share (cell,region,...) shape")
    regions = np.asarray(region_ids, dtype=np.int64)
    if regions.shape != (actual.shape[1],):
        raise RuntimeError("[mapping-check] region IDs do not match moment rows")
    trailing = int(np.prod(actual.shape[2:], dtype=np.int64)) if actual.ndim > 2 else 1
    actual_flat = actual.reshape(actual.shape[0], actual.shape[1], trailing)
    expected_flat = expected.reshape(expected.shape[0], expected.shape[1], trailing)
    contribution = np.ascontiguousarray(contribution_scales, dtype=np.float64).reshape(actual_flat.shape)
    characteristic = np.ascontiguousarray(characteristic_scales, dtype=np.float64).reshape(actual_flat.shape)
    if np.any(~np.isfinite(contribution)) or np.any(contribution < 0.0):
        raise RuntimeError("[mapping-check] mapping contribution scales must be finite and nonnegative")
    if np.any(~np.isfinite(characteristic)) or np.any(characteristic < 0.0):
        raise RuntimeError("[mapping-check] mapping characteristic scales must be finite and nonnegative")
    diagnostics: list[CheckResult] = []
    for cell in range(actual.shape[0]):
        for region in range(actual.shape[1]):
            for component in range(trailing):
                scale = max(
                    float(contribution[cell, region, component]),
                    float(characteristic[cell, region, component]),
                    float(physical_floor),
                )
                residual = float(actual_flat[cell, region, component] - expected_flat[cell, region, component])
                tolerance = EPS_FACTOR * scale
                normalized = abs(residual) / scale
                passed = abs(residual) <= tolerance and normalized <= NORMALIZED_RESIDUAL_LIMIT
                diagnostic = CheckResult(
                    "per-cell-per-zone-mapping", component if trailing > 1 else None,
                    int(regions[region]), abs(residual), normalized, tolerance, scale,
                    float(physical_floor), units, passed,
                )
                diagnostics.append(diagnostic)
                if not passed:
                    raise RuntimeError(f"[per-cell-per-zone-mapping] cell_id={cell} {diagnostic.log_line()}")
    return tuple(diagnostics)


def zone_reconstruction_check(
    zone_values: np.ndarray,
    unsplit: np.ndarray,
    *,
    physical_floor: float,
    units: str,
) -> CheckResult:
    """
    Checks that the zone loads of all regions add up to the unsplit load.
    """

    zones = np.ascontiguousarray(zone_values, dtype=np.float64)
    total = np.ascontiguousarray(unsplit, dtype=np.float64)
    if zones.ndim < 1 or zones.shape[1:] != total.shape:
        raise RuntimeError("[zone-reconstruction] zone arrays must have one leading region dimension")
    reconstructed = np.zeros_like(total)
    for region in range(zones.shape[0]):
        reconstructed += zones[region]
    residual_array = reconstructed - total
    scale = max(float(np.sum(np.abs(total))), float(np.sum(np.abs(zones))), float(physical_floor))
    absolute = float(np.max(np.abs(residual_array), initial=0.0))
    tolerance = EPS_FACTOR * scale
    diagnostic = CheckResult(
        "zone-reconstruction", None, None, absolute, absolute / scale, tolerance,
        scale, float(physical_floor), units, absolute <= tolerance,
    )
    if not diagnostic.passed:
        raise RuntimeError(f"[zone-reconstruction] {diagnostic.log_line()}")
    return diagnostic


class CrightonChecks:
    """
    A class to check the Crighton zero sums (mass and momentum) of the Lighthill source and lighthill_h.
    Each check keeps its own scale, globally and for each region it is given.
    """

    def __init__(
        self,
        *,
        source_floor: float,
        source_units: str,
        h_floor: float,
        h_units: str,
    ):
        self._source_floor = float(source_floor)
        self._source_units = source_units
        self._h_floor = float(h_floor)
        self._h_units = h_units
        self.source_check = ScaledRoundoffCheck(source_floor, source_units)
        self.h_checks = tuple(ScaledRoundoffCheck(h_floor, h_units) for _ in range(3))
        self._region_source_checks: dict[int, ScaledRoundoffCheck] = {}
        self._region_h_checks: dict[int, tuple[ScaledRoundoffCheck, ...]] = {}

    def evaluate(
        self,
        source_contributions: np.ndarray,
        h_contributions: np.ndarray,
        *,
        region_weights: np.ndarray | None,
        region_ids: Sequence[int],
        prefix: str,
    ) -> tuple[CheckResult, ...]:
        source = np.ascontiguousarray(source_contributions, dtype=np.float64)
        h = np.ascontiguousarray(h_contributions, dtype=np.float64)
        if h.shape != (*source.shape, 3):
            raise RuntimeError("[crighton-shape] h contributions must append three components to source shape")
        diagnostics = [self.source_check.evaluate_zero(source, check=f"{prefix}-crighton-mass")]
        for component in range(3):
            diagnostics.append(
                self.h_checks[component].evaluate_zero(
                    h[..., component], check=f"{prefix}-crighton-momentum", component=component
                )
            )
        # Zero sums of each region
        if region_weights is None:
            return tuple(diagnostics)
        regions = np.asarray(region_weights, dtype=np.float64)
        ids = np.asarray(region_ids, dtype=np.int64)
        if regions.shape[1:] != source.shape or ids.shape != (regions.shape[0],):
            raise RuntimeError("[crighton-region] region weights/IDs do not match contribution shape")
        for region in range(regions.shape[0]):
            region_id = int(ids[region])
            source_check = self._region_source_checks.setdefault(
                region_id, ScaledRoundoffCheck(self._source_floor, self._source_units)
            )
            h_checks = self._region_h_checks.setdefault(
                region_id,
                tuple(ScaledRoundoffCheck(self._h_floor, self._h_units) for _ in range(3)),
            )
            diagnostics.append(
                source_check.evaluate_zero(
                    source * regions[region], check=f"{prefix}-crighton-region-mass",
                    region_id=region_id,
                )
            )
            for component in range(3):
                diagnostics.append(
                    h_checks[component].evaluate_zero(
                        h[..., component] * regions[region], check=f"{prefix}-crighton-region-momentum",
                        component=component, region_id=region_id,
                    )
                )
        return tuple(diagnostics)
