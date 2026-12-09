"""
Windows of the source regions at the CFD points and at the acoustic points.
"""

from __future__ import annotations

import numpy as np

from .data import FORMAT_NAME, REGION_BOX, REGION_SPHERE, VolumeStaticData


def half_hann(zeta: np.ndarray, core: float, width: float) -> np.ndarray:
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
                value *= half_hann(np.abs(coordinate - center[axis]), core[axis], width[axis])
            result[region] = value
        elif region_type == REGION_SPHERE:
            center = np.asarray(static.sphere_center[region], dtype=np.float64)
            radius = np.sqrt(
                (static.x - center[0]) ** 2
                + (static.y - center[1]) ** 2
                + (static.z - center[2]) ** 2
            )
            result[region] = half_hann(radius, float(core[0]), float(width[0]))
        else:
            raise ValueError(f"{FORMAT_NAME}: region_type contains a value other than 1=box or 2=sphere.")
    return result


def combined_window_value(region_values: np.ndarray) -> np.ndarray:
    return 1.0 - np.prod(1.0 - np.asarray(region_values, dtype=np.float64), axis=0)


def region_values_at_points(static: VolumeStaticData, points: np.ndarray) -> np.ndarray:
    """
    Evaluates the half-Hann window of each box or sphere region at the given points, shape (n_regions, n).
    """

    xyz = np.ascontiguousarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.all(np.isfinite(xyz)):
        raise RuntimeError("[window-points] window query points must have finite shape (n,3)")
    result = np.empty((len(static.region_id), len(xyz)), dtype=np.float64)
    for ordinal, kind in enumerate(np.asarray(static.region_type, dtype=np.int32)):
        core = np.asarray(static.window_core[ordinal], dtype=np.float64)
        width = np.asarray(static.window_width[ordinal], dtype=np.float64)
        if int(kind) == REGION_BOX:
            center = 0.5 * (static.box_min[ordinal] + static.box_max[ordinal])
            value = np.ones(len(xyz), dtype=np.float64)
            for axis in range(3):
                value *= half_hann(np.abs(xyz[:, axis] - center[axis]), core[axis], width[axis])
            result[ordinal] = value
        elif int(kind) == REGION_SPHERE:
            distance = np.linalg.norm(xyz - static.sphere_center[ordinal], axis=1)
            result[ordinal] = half_hann(distance, float(core[0]), float(width[0]))
        else:
            raise RuntimeError(f"[window-region-type] unsupported region_type {int(kind)}")
    return np.ascontiguousarray(result)


def combined_and_zone_weights(region_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes the combined window of all regions and the zone weights, the region windows divided by their sum.
    """
    values = np.ascontiguousarray(region_values, dtype=np.float64)
    if values.ndim < 2 or np.any(values < 0.0) or np.any(values > 1.0):
        raise RuntimeError("[window-range] region window values must lie in [0,1]")
    combined = combined_window_value(values)
    denominator = np.sum(values, axis=0, dtype=np.float64)
    zones = np.divide(
        values,
        denominator[None, ...],
        out=np.zeros_like(values),
        where=denominator[None, ...] != 0.0,
    )
    # Check the zone weights at active points
    active = denominator > 0.0
    if np.any(active) and not np.allclose(
        np.sum(zones, axis=0)[active],
        1.0,
        rtol=64.0 * np.finfo(np.float64).eps,
        atol=64.0 * np.finfo(np.float64).eps,
    ):
        raise RuntimeError("[window-partition] diagnostic zone weights do not sum to one")
    return np.ascontiguousarray(combined), np.ascontiguousarray(zones)


def independently_damped_region_mask(region_values: np.ndarray) -> np.ndarray:
    """
    Marks the regions whose window support no other region overlaps.
    """

    values = np.ascontiguousarray(region_values, dtype=np.float64)
    if values.ndim < 2 or not np.all(np.isfinite(values)):
        raise RuntimeError(
            "[window-region-independence] region window values must have one region and at least one point dimension"
        )
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise RuntimeError("[window-region-independence] region window values must lie in [0,1]")
    active = values > 0.0
    overlap = np.sum(active, axis=0, dtype=np.int64) > 1
    point_axes = tuple(range(1, active.ndim))
    has_support = np.any(active, axis=point_axes)
    intersects_overlap = np.any(active & overlap[None, ...], axis=point_axes)
    return np.ascontiguousarray(has_support & ~intersects_overlap)


def target_window_data(
    static: VolumeStaticData, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    region_values = region_values_at_points(static, points)
    combined, zones = combined_and_zone_weights(region_values)
    return combined, zones, region_values


def native_window_data(
    static: VolumeStaticData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    region_values = region_window_values(static)
    combined, zones = combined_and_zone_weights(region_values)
    return combined, zones, region_values
