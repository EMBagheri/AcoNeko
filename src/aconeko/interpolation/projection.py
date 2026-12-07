"""
Native cell moments, the conservative correction of the Gauss point samples and the Galerkin load.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .errors import InterpolationError, RetryableQuadratureError
from .mesh import TET4, AcousticMesh, AcousticQuadrature


@dataclass(frozen=True)
class ProjectionConfig:
    """
    Settings of the conservative correction.

    Parameters
    ----------
    svd_relative_cutoff : float, optional
        Relative cutoff of the singular values (default is 1e-12).
    correction_quality_limit : float, optional
        Largest ratio of the weighted correction norm to the reference norm of a cell (default is 4).
    correction_reference_floor : float, optional
        Smallest reference norm (default is 1e-30).
    moment_floor : float, optional
        Smallest moment scale of the tolerances (default is 1e-30).
    """

    svd_relative_cutoff: float = 1.0e-12
    correction_quality_limit: float = 4.0
    correction_reference_floor: float = 1.0e-30
    moment_floor: float = 1.0e-30

    def __post_init__(self) -> None:
        numeric = np.asarray(
            (
                self.svd_relative_cutoff,
                self.correction_quality_limit,
                self.correction_reference_floor,
                self.moment_floor,
            ),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(numeric)) or np.any(numeric <= 0.0):
            raise InterpolationError("projection-config", "projection cutoffs, limit, and physical floors must be finite and positive")


@dataclass(frozen=True)
class ProjectionResult:
    corrected: np.ndarray
    corrected_moments: np.ndarray
    native_moments: np.ndarray
    maximum_correction_ratio: float
    moment_scales: np.ndarray


@dataclass(frozen=True)
class GalerkinResult:
    global_load: np.ndarray
    zone_global_loads: np.ndarray


def _component_view(values: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    array = np.ascontiguousarray(values, dtype=np.float64)
    if array.ndim < 1:
        raise InterpolationError("projection-shape", "field values require a point dimension")
    trailing = tuple(array.shape[1:])
    components = int(np.prod(trailing, dtype=np.int64)) if trailing else 1
    return array.reshape(array.shape[0], components), trailing


def canonical_native_moments(
    ownership: tuple[np.ndarray, np.ndarray, np.ndarray],
    point_ids: Sequence[int],
    physical_weights: Sequence[float],
    values: np.ndarray,
    zone_weights: np.ndarray,
    n_cells: int,
) -> np.ndarray:
    """
    Computes for each acoustic cell and region the native moment of the CFD points that lie in the cell.
    Every CFD point adds its share of w_jacobian times its zone weight times the field value to the moment of each of its cells.
    The moments have shape (n_cells, n_regions). A vector field like lighthill_h adds a last axis of length 3.
    """

    donor = np.ascontiguousarray(ownership[0], dtype=np.int64)
    owner = np.ascontiguousarray(ownership[1], dtype=np.int64)
    share = np.ascontiguousarray(ownership[2], dtype=np.float64)
    ids = np.ascontiguousarray(point_ids, dtype=np.int64)
    weights = np.ascontiguousarray(physical_weights, dtype=np.float64)
    field, trailing = _component_view(values)
    zones = np.ascontiguousarray(zone_weights, dtype=np.float64)
    count = len(ids)
    if weights.shape != (count,) or field.shape[0] != count or not donor.shape == owner.shape == share.shape:
        raise InterpolationError("native-moments", "owner, point, weight, and field lengths differ")
    if zones.ndim != 2 or zones.shape[1] != count:
        raise InterpolationError("native-moments", "zone_weights must have shape (region,donor_point)")
    if (
        np.any(owner < 0) or np.any(owner >= int(n_cells)) or np.any(donor < 0) or np.any(donor >= count)
        or np.unique(ids).size != ids.size
    ):
        raise InterpolationError("native-moments", "donor ownership/IDs are invalid")
    if np.any(weights <= 0.0) or not np.all(np.isfinite(field)) or not np.all(np.isfinite(zones)):
        raise InterpolationError("native-moments", "native weights must be positive and all inputs finite")
    active = np.sum(zones, axis=0) > 0.0
    if np.any(active) and not np.allclose(
        np.sum(zones, axis=0)[active], 1.0,
        rtol=64.0 * np.finfo(np.float64).eps,
        atol=64.0 * np.finfo(np.float64).eps,
    ):
        raise InterpolationError("zone-reconstruction", "native diagnostic zone weights do not sum to one")

    components = field.shape[1]
    moments = np.zeros((int(n_cells), zones.shape[0], components), dtype=np.float64)
    # Sort the points by cell, then by point_gid
    order = np.lexsort((ids[donor], owner))
    rows = donor[order]
    for region in range(zones.shape[0]):
        contribution = (weights * zones[region])[rows] * share[order]
        for component in range(components):
            moments[:, region, component] = np.bincount(
                owner[order], weights=contribution * field[rows, component], minlength=int(n_cells)
            )
    output_shape = (int(n_cells), zones.shape[0], *trailing)
    return np.ascontiguousarray(moments.reshape(output_shape))


def _moment_tolerance(terms_scale: float, target: float, floor: float) -> float:
    scale = max(float(terms_scale), abs(float(target)), float(floor))
    return 64.0 * np.finfo(np.float64).eps * scale


def conservative_correction(
    raw_samples: np.ndarray,
    quadrature: AcousticQuadrature,
    target_zone_weights: np.ndarray,
    native_moments: np.ndarray,
    region_ids: Sequence[int],
    *,
    config: ProjectionConfig,
) -> ProjectionResult:
    """
    Corrects the samples of each cell with the smallest weighted change that gives the native moment of every region.
    """

    cfg = config
    raw, trailing = _component_view(raw_samples)
    zones = np.ascontiguousarray(target_zone_weights, dtype=np.float64)
    native_array = np.ascontiguousarray(native_moments, dtype=np.float64)
    n_cells = len(quadrature.cell_offsets) - 1
    n_regions = zones.shape[0] if zones.ndim == 2 else -1
    components = raw.shape[1]
    expected_native_shape = (n_cells, n_regions, *trailing)
    if raw.shape[0] != len(quadrature.points) or zones.shape != (n_regions, len(quadrature.points)):
        raise InterpolationError("projection-shape", "raw samples and target zones must match acoustic quadrature points")
    if native_array.shape != expected_native_shape:
        raise InterpolationError("projection-shape", f"native moments must have shape {expected_native_shape}")
    ordered_region_ids = np.ascontiguousarray(region_ids, dtype=np.int64)
    if ordered_region_ids.shape != (n_regions,) or np.any(np.diff(ordered_region_ids) <= 0):
        raise InterpolationError("projection-region-order", "region IDs must be strictly increasing")
    if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(zones)) or not np.all(np.isfinite(native_array)):
        raise InterpolationError("projection-nonfinite", "projection inputs must be finite")

    native_flat = native_array.reshape(n_cells, n_regions, components)
    corrected = raw.copy()
    raw_moments = np.zeros_like(native_flat)
    corrected_moments = np.zeros_like(native_flat)
    moment_scales = np.zeros_like(native_flat)
    maximum_ratio = 0.0
    for cell_id in range(n_cells):
        selection = quadrature.cell_slice(cell_id)
        weights = quadrature.weights[selection]
        chi = zones[:, selection]
        root_weights = np.sqrt(weights)
        for component in range(components):
            raw_cell = raw[selection, component]
            for region in range(n_regions):
                raw_moments[cell_id, region, component] = np.sum(
                    weights * chi[region] * raw_cell, dtype=np.float64
                )
            rhs_all = native_flat[cell_id, :, component] - raw_moments[cell_id, :, component]
            support_norm = np.sqrt(np.sum(weights[None, :] * chi**2, axis=1, dtype=np.float64))
            support_threshold = cfg.svd_relative_cutoff * max(float(np.max(support_norm, initial=0.0)), np.finfo(np.float64).tiny)
            supported = support_norm > support_threshold
            missing = np.flatnonzero(~supported & (np.abs(native_flat[cell_id, :, component]) > cfg.moment_floor))
            if missing.size:
                region = int(missing[0])
                raise RetryableQuadratureError(
                    "native-without-target-support",
                    f"cell_id={cell_id} region_id={int(ordered_region_ids[region])} component={component} has native contribution without active target support",
                )
            active_rows = np.flatnonzero(supported)
            delta = np.zeros_like(raw_cell)
            rank = 0
            if active_rows.size:
                matrix = root_weights[None, :] * chi[active_rows]
                rhs = rhs_all[active_rows]
                left, singular, right_t = np.linalg.svd(matrix, full_matrices=True)
                cutoff = cfg.svd_relative_cutoff * max(float(singular[0]), np.finfo(np.float64).tiny)
                rank = int(np.count_nonzero(singular > cutoff))
                if rank < active_rows.size:
                    inconsistency = left[:, rank:].T @ rhs
                    tolerance = 64.0 * np.finfo(np.float64).eps * max(
                        float(np.sum(np.abs(rhs), dtype=np.float64)), cfg.moment_floor
                    )
                    if np.any(np.abs(inconsistency) > tolerance):
                        raise RetryableQuadratureError(
                            "rank-deficient-constraints",
                            f"cell_id={cell_id} component={component} has rank-deficient nonredundant region constraints rank={rank}/{active_rows.size}",
                        )
                weighted_delta = right_t[:rank].T @ (
                    (left[:, :rank].T @ rhs) / singular[:rank]
                )
                delta = weighted_delta / root_weights
                # Clean up the roundoff of the SVD solution
                for _ in range(2):
                    residual = rhs - matrix @ (root_weights * delta)
                    if np.all(residual == 0.0) or rank == 0:
                        break
                    cleanup = right_t[:rank].T @ ((left[:, :rank].T @ residual) / singular[:rank])
                    delta += cleanup / root_weights
            correction_norm = float(np.sqrt(np.sum(weights * delta**2, dtype=np.float64)))
            raw_norm = float(np.sqrt(np.sum(weights * raw_cell**2, dtype=np.float64)))
            native_scale = float(np.linalg.norm(native_flat[cell_id, :, component])) / max(
                np.sqrt(float(np.sum(weights))), np.finfo(np.float64).tiny
            )
            reference_norm = max(raw_norm, native_scale, cfg.correction_reference_floor)
            ratio = correction_norm / reference_norm
            if ratio > cfg.correction_quality_limit:
                raise RetryableQuadratureError(
                    "correction-quality",
                    f"cell_id={cell_id} component={component} correction_ratio={ratio:.17g} exceeds the limit {cfg.correction_quality_limit:.17g}",
                )
            maximum_ratio = max(maximum_ratio, ratio)
            corrected[selection, component] = raw_cell + delta
            # Scale the roundoff by the samples and the correction before they cancel
            magnitude = np.abs(raw_cell) + np.abs(delta)
            for region in range(n_regions):
                terms = weights * chi[region] * corrected[selection, component]
                actual = float(np.sum(terms, dtype=np.float64))
                corrected_moments[cell_id, region, component] = actual
                moment_scales[cell_id, region, component] = np.sum(weights * chi[region] * magnitude, dtype=np.float64)
                residual = actual - float(native_flat[cell_id, region, component])
                tolerance = _moment_tolerance(
                    moment_scales[cell_id, region, component],
                    float(native_flat[cell_id, region, component]),
                    cfg.moment_floor,
                )
                if abs(residual) > tolerance:
                    raise RetryableQuadratureError(
                        "mapping-residual",
                        f"cell_id={cell_id} region_id={int(ordered_region_ids[region])} component={component} corrected moment residual={residual:.17g} tolerance={tolerance:.17g}",
                    )
    return ProjectionResult(
        corrected.reshape((len(raw), *trailing)) if trailing else corrected[:, 0],
        corrected_moments.reshape(expected_native_shape),
        native_array.copy(),
        maximum_ratio,
        moment_scales.reshape(expected_native_shape),
    )


def assemble_galerkin_load(
    mesh: AcousticMesh,
    quadrature: AcousticQuadrature,
    corrected_samples: np.ndarray,
    target_zone_weights: np.ndarray,
    native_moments: np.ndarray,
    *,
    moment_floor: float,
) -> GalerkinResult:
    """
    Galerkin assembly of the nodal load from the corrected samples (Gauss weights times shape values times samples).
    A nodal load is also assembled for each zone.
    The zone loads must add up to the total load. Summed over all nodes, the total load gives the sum of the native moments.
    """
    values, trailing = _component_view(corrected_samples)
    zones = np.ascontiguousarray(target_zone_weights, dtype=np.float64)
    native = np.ascontiguousarray(native_moments, dtype=np.float64)
    components = values.shape[1]
    n_regions = zones.shape[0]
    expected_native = (mesh.n_cells, n_regions, *trailing)
    if values.shape[0] != len(quadrature.points) or zones.shape[1] != values.shape[0] or native.shape != expected_native:
        raise InterpolationError("galerkin-shape", "Galerkin inputs do not share mesh/quadrature/region dimensions")
    max_nodes = mesh.max_nodes_per_cell
    cell_count = mesh.n_cells * max_nodes
    cell_loads = np.zeros((mesh.n_cells, max_nodes, components), dtype=np.float64)
    zone_cell = np.zeros((n_regions, mesh.n_cells, max_nodes, components), dtype=np.float64)
    # Loads of each cell from its Gauss points
    base = quadrature.weights[:, None] * quadrature.shape_values
    point, local_node = np.nonzero(base != 0.0)
    slot = quadrature.cell_ids[point] * max_nodes + local_node
    for component in range(components):
        contribution = base[point, local_node] * values[point, component]
        cell_loads[:, :, component] = np.bincount(slot, weights=contribution, minlength=cell_count).reshape(
            mesh.n_cells, max_nodes
        )
        for region in range(n_regions):
            zone_cell[region, :, :, component] = np.bincount(
                slot, weights=contribution * zones[region, point], minlength=cell_count
            ).reshape(mesh.n_cells, max_nodes)
    # Add the cell loads to the nodes, cell by cell
    node_counts = np.where(mesh.types == TET4, 4, 8)
    cell, local_node = np.nonzero(np.arange(max_nodes)[None, :] < node_counts[:, None])
    node = mesh.connectivity[cell, local_node] - 1
    global_load = np.zeros((mesh.n_nodes, components), dtype=np.float64)
    zone_global = np.zeros((n_regions, mesh.n_nodes, components), dtype=np.float64)
    for component in range(components):
        global_load[:, component] = np.bincount(
            node, weights=cell_loads[cell, local_node, component], minlength=mesh.n_nodes
        )
        for region in range(n_regions):
            zone_global[region, :, component] = np.bincount(
                node, weights=zone_cell[region, cell, local_node, component], minlength=mesh.n_nodes
            )
    nodal_sum = np.sum(global_load, axis=0, dtype=np.float64)
    native_flat = native.reshape(mesh.n_cells, n_regions, components)
    expected_sum = np.sum(native_flat, axis=(0, 1), dtype=np.float64)
    terms_scale = np.sum(np.abs(cell_loads), axis=(0, 1), dtype=np.float64)
    tolerance = 64.0 * np.finfo(np.float64).eps * np.maximum.reduce(
        (terms_scale, np.abs(expected_sum), np.full(components, float(moment_floor)))
    )
    if np.any(np.abs(nodal_sum - expected_sum) > tolerance):
        raise InterpolationError("galerkin-partition", "partition of unity did not tie nodal sums to native moments")
    if not np.allclose(
        np.sum(zone_global, axis=0),
        global_load,
        rtol=64.0 * np.finfo(np.float64).eps,
        atol=64.0 * np.finfo(np.float64).eps * float(moment_floor),
    ):
        raise InterpolationError("zone-reconstruction", "split zone Galerkin loads do not reconstruct the unsplit load")
    def restore(array: np.ndarray, leading: tuple[int, ...]) -> np.ndarray:
        shape = (*leading, *trailing) if trailing else leading
        return np.ascontiguousarray(array.reshape(shape))
    return GalerkinResult(
        restore(global_load, (mesh.n_nodes,)),
        restore(zone_global, (n_regions, mesh.n_nodes)),
    )
