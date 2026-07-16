"""
Conservation checks for the filtered and interpolated source fields.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import InterpolationError


EPS_FACTOR = 64.0 * np.finfo(np.float64).eps
NORMALIZED_RESIDUAL_LIMIT = 1.0e-12


@dataclass(frozen=True)
class GateDiagnostic:
    """
    Stores the residuals, the tolerance and the scale of one check for the log.
    """
    gate: str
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
            f"gate={self.gate} component={component} region={region} "
            f"absolute_residual={self.absolute_residual:.17g} "
            f"normalized_residual={self.normalized_residual:.17g} "
            f"tolerance={self.tolerance:.17g} scale={self.characteristic_scale:.17g} "
            f"floor={self.physical_floor:.17g} units={self.units} passed={str(self.passed).lower()}"
        )


class ScaledRoundoffGate:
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
        floor = float(physical_floor)
        if not np.isfinite(floor) or floor <= 0.0:
            raise InterpolationError("gate-floor", "a positive finite physical floor must be configured")
        self.physical_floor = floor
        self.units = units
        self.characteristic_scale: float | None = None

    def evaluate_zero(
        self,
        contributions: np.ndarray,
        *,
        gate: str,
        component: int | None = None,
        region_id: int | None = None,
    ) -> GateDiagnostic:
        values = np.ascontiguousarray(contributions, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(values)):
            raise InterpolationError("gate-nonfinite", f"{gate} contributions contain nonfinite values")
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
        diagnostic = GateDiagnostic(
            gate,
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
            raise InterpolationError(gate, diagnostic.log_line())
        return diagnostic


def mapping_gate(
    corrected_moments: np.ndarray,
    native_moments: np.ndarray,
    region_ids: Sequence[int],
    *,
    physical_floor: float,
    units: str,
    contribution_scales: np.ndarray,
    characteristic_scales: np.ndarray,
) -> tuple[GateDiagnostic, ...]:
    """
    Checks for every acoustic cell and region that the corrected moment equals the native moment.
    """

    actual = np.ascontiguousarray(corrected_moments, dtype=np.float64)
    expected = np.ascontiguousarray(native_moments, dtype=np.float64)
    if actual.shape != expected.shape or actual.ndim < 2:
        raise InterpolationError("mapping-gate", "corrected and native moment arrays must share (cell,region,...) shape")
    regions = np.asarray(region_ids, dtype=np.int64)
    if regions.shape != (actual.shape[1],):
        raise InterpolationError("mapping-gate", "region IDs do not match moment rows")
    trailing = int(np.prod(actual.shape[2:], dtype=np.int64)) if actual.ndim > 2 else 1
    actual_flat = actual.reshape(actual.shape[0], actual.shape[1], trailing)
    expected_flat = expected.reshape(expected.shape[0], expected.shape[1], trailing)
    contribution = np.ascontiguousarray(contribution_scales, dtype=np.float64).reshape(actual_flat.shape)
    characteristic = np.ascontiguousarray(characteristic_scales, dtype=np.float64).reshape(actual_flat.shape)
    if np.any(~np.isfinite(contribution)) or np.any(contribution < 0.0):
        raise InterpolationError("mapping-gate", "mapping contribution scales must be finite and nonnegative")
    if np.any(~np.isfinite(characteristic)) or np.any(characteristic < 0.0):
        raise InterpolationError("mapping-gate", "mapping characteristic scales must be finite and nonnegative")
    diagnostics: list[GateDiagnostic] = []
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
                diagnostic = GateDiagnostic(
                    "per-cell-per-zone-mapping", component if trailing > 1 else None,
                    int(regions[region]), abs(residual), normalized, tolerance, scale,
                    float(physical_floor), units, passed,
                )
                diagnostics.append(diagnostic)
                if not passed:
                    raise InterpolationError("per-cell-per-zone-mapping", f"cell_id={cell} {diagnostic.log_line()}")
    return tuple(diagnostics)


def zone_reconstruction_gate(
    zone_values: np.ndarray,
    unsplit: np.ndarray,
    *,
    physical_floor: float,
    units: str,
) -> GateDiagnostic:
    """
    Checks that the zone loads of all regions add up to the unsplit load.
    """

    zones = np.ascontiguousarray(zone_values, dtype=np.float64)
    total = np.ascontiguousarray(unsplit, dtype=np.float64)
    if zones.ndim < 1 or zones.shape[1:] != total.shape:
        raise InterpolationError("zone-reconstruction", "zone arrays must have one leading region dimension")
    reconstructed = np.zeros_like(total)
    for region in range(zones.shape[0]):
        reconstructed += zones[region]
    residual_array = reconstructed - total
    scale = max(float(np.sum(np.abs(total))), float(np.sum(np.abs(zones))), float(physical_floor))
    absolute = float(np.max(np.abs(residual_array), initial=0.0))
    tolerance = EPS_FACTOR * scale
    diagnostic = GateDiagnostic(
        "zone-reconstruction", None, None, absolute, absolute / scale, tolerance,
        scale, float(physical_floor), units, absolute <= tolerance,
    )
    if not diagnostic.passed:
        raise InterpolationError("zone-reconstruction", diagnostic.log_line())
    return diagnostic
