"""
Sampling of the CFD source fields at the Gauss points of the acoustic cells.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .errors import InterpolationError


POINT_INTERPOLATOR = "multiple_point_legendre_numpy"
MAX_POINTS_PER_BATCH = 256
COMM_PATTERN = "point_to_point"
ELEMENT_BOX_EXPANSION = 0.01
NEWTON_MAX_ITERATIONS = 50
NEWTON_TOLERANCE = 10.0 * np.finfo(np.float64).eps
ROUNDOFF = 1024.0 * np.finfo(np.float64).eps


def _diagnostic_coordinate(point: np.ndarray) -> str:
    return "(" + ",".join(f"{float(value):.17g}" for value in point) + ")"


def _element_bounds(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, element_ids: np.ndarray
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    result = []
    for index, element_id in enumerate(element_ids):
        coordinates = np.column_stack((x[index].reshape(-1), y[index].reshape(-1), z[index].reshape(-1)))
        result.append((int(element_id), np.min(coordinates, axis=0), np.max(coordinates, axis=0)))
    return result


def ambiguous_interface_points(
    points: np.ndarray,
    element_bounds: Iterable[tuple[int, np.ndarray, np.ndarray]],
    *,
    tolerance: float,
) -> list[tuple[int, tuple[int, ...]]]:
    """
    Finds the acoustic points on the faces of the bounding boxes of two or more source elements.

    Parameters
    ----------
    points : ndarray
        Acoustic points, shape (n, 3).
    element_bounds : iterable
        Element ID with the lower and upper corner of its box.
    tolerance : float
        Relative tolerance on the box faces.

    Returns
    -------
    list
        Index of each such point with the IDs of its elements.
    """

    xyz = np.asarray(points, dtype=np.float64)
    bounds = tuple(element_bounds)
    ambiguous: list[tuple[int, tuple[int, ...]]] = []
    for point_index, point in enumerate(xyz):
        boundary_candidates: list[int] = []
        for element_id, lower, upper in bounds:
            scale = max(1.0, float(np.max(np.abs(np.concatenate((point, lower, upper))))))
            tol = tolerance * scale
            if np.all(point >= lower - tol) and np.all(point <= upper + tol) and np.any(
                np.isclose(point, lower, rtol=0.0, atol=tol)
                | np.isclose(point, upper, rtol=0.0, atol=tol)
            ):
                boundary_candidates.append(element_id)
        unique = tuple(sorted(set(boundary_candidates)))
        if len(unique) > 1:
            ambiguous.append((point_index, unique))
    return ambiguous


class SpectralSampler:
    """
    A class to interpolate spectral element fields to the active acoustic points with pySEMTools.
    The points are located in the elements once. A point on the box faces of several elements takes the value of the element with the lowest element_gid.

    Parameters
    ----------
    points : ndarray
        Gauss points of the acoustic cells, shape (n, 3).
    source_x, source_y, source_z : ndarray
        Coordinates of the element points, shape (nel, lz, ly, lx).
    source_element_ids : sequence of int
        The element_gid of each element.
    active_mask : sequence of bool
        True for the points to evaluate.
    """

    def __init__(
        self,
        points: np.ndarray,
        source_x: np.ndarray,
        source_y: np.ndarray,
        source_z: np.ndarray,
        source_element_ids: Sequence[int],
        *,
        active_mask: Sequence[bool],
    ):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or not np.all(np.isfinite(self.points)):
            raise InterpolationError("sampling-points", "acoustic points must be finite with shape (n,3)")
        self.active_mask = np.asarray(active_mask, dtype=bool)
        if self.active_mask.shape != (len(self.points),):
            raise InterpolationError("sampling-support", "active_mask must contain one value per acoustic point")
        self.active_indices = np.flatnonzero(self.active_mask)
        self.active_points = np.ascontiguousarray(self.points[self.active_indices])

        source_arrays = tuple(np.ascontiguousarray(value, dtype=np.float64) for value in (source_x, source_y, source_z))
        if any(value.ndim != 4 for value in source_arrays) or any(value.shape != source_arrays[0].shape for value in source_arrays):
            raise InterpolationError("sampling-source-mesh", "source coordinate arrays must share shape (nel,k,j,i)")
        if source_arrays[0].shape[1] < 2 or len(set(source_arrays[0].shape[1:])) != 1:
            raise InterpolationError("sampling-source-mesh", "spectral elements require one tensor order >= 2")
        if not all(np.all(np.isfinite(value)) for value in source_arrays):
            raise InterpolationError("sampling-source-mesh", "source coordinates must be finite")
        self.source_shape = source_arrays[0].shape
        element_ids = np.ascontiguousarray(source_element_ids, dtype=np.int64)
        if element_ids.shape != (self.source_shape[0],):
            raise InterpolationError("sampling-source-mesh", "source_element_ids length does not match the elements")

        # Points on the faces of two or more elements
        shared = ambiguous_interface_points(
            self.active_points,
            _element_bounds(*source_arrays, element_ids),
            tolerance=max(NEWTON_TOLERANCE, 512.0 * np.finfo(np.float64).eps),
        )
        self._shared_rows = np.asarray([row for row, _ in shared], dtype=np.int64)
        self._groups: list = []
        if len(self.active_points) == 0:
            return
        try:
            from mpi4py import MPI
            from pysemtools.datatypes.msh import Mesh
            from pysemtools.interpolation.probes import Probes
        except ImportError as exc:
            raise InterpolationError(
                "dependency",
                f"spectral element sources need pySEMTools: pip install extremeflow-pysemtools ({exc})",
            ) from exc
        self._comm = MPI.COMM_SELF

        # Color the elements, one element of each shared point per color
        index_of = {int(gid): index for index, gid in enumerate(element_ids)}
        neighbours: dict[int, set[int]] = {}
        for _, members in shared:
            indices = {index_of[int(gid)] for gid in members}
            for element in indices:
                neighbours.setdefault(element, set()).update(indices)
        colour: dict[int, int] = {}
        for element in sorted(neighbours):
            used = {colour.get(other) for other in neighbours[element]}
            colour[element] = min(set(range(len(used) + 1)) - used)
        positions: dict[int, list[int]] = {}
        for position, (_, members) in enumerate(shared):
            for gid in members:
                positions.setdefault(colour[index_of[int(gid)]], []).append(position)
        groups = [(None, np.setdiff1d(np.arange(len(self.active_points)), self._shared_rows))]
        for value in sorted(positions):
            elements = np.asarray(sorted(item for item, tint in colour.items() if tint == value), dtype=np.int64)
            groups.append((elements, np.asarray(positions[value], dtype=np.int64)))

        pair_shared: list[int] = []
        pair_gid: list[int] = []
        for elements, rows in groups:
            if rows.size == 0:
                continue
            selection = slice(None) if elements is None else elements
            mesh = Mesh(
                self._comm,
                x=source_arrays[0][selection],
                y=source_arrays[1][selection],
                z=source_arrays[2][selection],
                elmap=element_ids[selection],
                create_connectivity=False,
                bckend="numpy",
            )
            active_rows = rows if elements is None else self._shared_rows[rows]
            probes = Probes(
                self._comm,
                probes=np.ascontiguousarray(self.active_points[active_rows]),
                msh=mesh,
                write_coords=False,
                progress_bar=False,
                point_interpolator_type=POINT_INTERPOLATOR,
                max_pts=MAX_POINTS_PER_BATCH,
                find_points_comm_pattern=COMM_PATTERN,
                elem_percent_expansion=ELEMENT_BOX_EXPANSION,
                find_points_tol=NEWTON_TOLERANCE,
                find_points_max_iter=NEWTON_MAX_ITERATIONS,
            )
            itp = probes.itp
            err = np.ascontiguousarray(itp.err_code, dtype=np.int32)
            found = err == 1
            self._groups.append((elements, rows, probes, found))
            if elements is not None:
                pair_shared.extend(rows[found].tolist())
                pair_gid.extend(element_ids[elements[np.asarray(itp.el_owner)[found]]].tolist())
                continue
            # Every active point must lie in an element
            misses = np.flatnonzero(~found)
            if misses.size:
                index = int(active_rows[misses[0]])
                pattern = np.ascontiguousarray(itp.test_pattern, dtype=np.float64)
                raise InterpolationError(
                    "sampling-uncovered",
                    f"acoustic point {int(self.active_indices[index])} at "
                    f"{_diagnostic_coordinate(self.active_points[index])} is not inside a "
                    f"source element (err_code={int(err[misses[0]])}, "
                    f"residual={float(pattern[misses[0]]):.17g})",
                )

        # Every shared point must lie in one of its elements
        self._pair_shared = np.asarray(pair_shared, dtype=np.int64)
        self._pair_gid = np.asarray(pair_gid, dtype=np.int64)
        missing = np.setdiff1d(np.arange(len(shared)), self._pair_shared)
        if missing.size:
            index = int(self._shared_rows[missing[0]])
            raise InterpolationError(
                "sampling-uncovered",
                f"acoustic point {int(self.active_indices[index])} at "
                f"{_diagnostic_coordinate(self.active_points[index])} is not inside a source element",
            )
        order = np.lexsort((self._pair_gid, self._pair_shared))
        self._chosen = order[np.searchsorted(self._pair_shared[order], np.arange(len(shared)))]

    def sample(self, fields: Sequence[np.ndarray], *, time: float) -> np.ndarray:
        """
        Interpolates the fields to the active points and sets the other points to zero.
        """

        local_fields = [np.ascontiguousarray(value, dtype=np.float64) for value in fields]
        for ordinal, field in enumerate(local_fields):
            if field.shape != self.source_shape or not np.all(np.isfinite(field)):
                raise InterpolationError("sampling-fields", f"field {ordinal} must be finite with shape {self.source_shape}")
        result = np.zeros((len(self.points), len(local_fields)), dtype=np.float64)
        pairs = []
        for elements, rows, probes, found in self._groups:
            probes.interpolate_from_field_list(
                float(time),
                local_fields if elements is None else [field[elements] for field in local_fields],
                self._comm,
                write_data=False,
            )
            interpolated = np.asarray(probes.interpolated_fields, dtype=np.float64)
            if interpolated.shape != (len(rows), len(local_fields) + 1):
                raise InterpolationError("sampling-result", "pySEMTools returned an unexpected result shape")
            if elements is None:
                result[self.active_indices[rows]] = interpolated[:, 1:]
            else:
                pairs.append(interpolated[found, 1:])
        if pairs:
            values = np.concatenate(pairs)
            chosen = values[self._chosen]
            # The elements of a shared point must agree to round-off
            spread = np.abs(values - chosen[self._pair_shared])
            limit = ROUNDOFF * np.asarray([np.max(np.abs(field)) for field in local_fields])
            above = np.argwhere(spread > limit[None, :])
            if above.size:
                pair, ordinal = (int(value) for value in above[0])
                shared = int(self._pair_shared[pair])
                raise InterpolationError(
                    "sampling-discontinuous",
                    f"field {ordinal} differs by {spread[pair, ordinal]:.3g} between elements "
                    f"{int(self._pair_gid[self._chosen[shared]])} and {int(self._pair_gid[pair])} "
                    f"at acoustic point {int(self.active_indices[self._shared_rows[shared]])}",
                )
            result[self.active_indices[self._shared_rows]] = chosen
        return np.ascontiguousarray(result)


class OnePointSampler:
    """
    A class to sample finite-volume sources with one value per cell.
    Every active acoustic point is assigned the cell with the nearest centre among the cells of its active regions.
    Its offset from that centre is stored for the gradient term.
    """

    def __init__(
        self,
        points: np.ndarray,
        source_x: np.ndarray,
        source_y: np.ndarray,
        source_z: np.ndarray,
        source_element_ids: Sequence[int],
        *,
        source_region_membership: np.ndarray,
        target_region_mask: np.ndarray,
        active_mask: Sequence[bool],
    ):
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or not np.all(np.isfinite(self.points)):
            raise InterpolationError("sampling-points", "acoustic points must be finite with shape (n,3)")
        self.active_mask = np.asarray(active_mask, dtype=bool)
        if self.active_mask.shape != (len(self.points),):
            raise InterpolationError("sampling-support", "active_mask must contain one value per acoustic point")
        self.active_indices = np.flatnonzero(self.active_mask)

        source_arrays = tuple(
            np.ascontiguousarray(value, dtype=np.float64)
            for value in (source_x, source_y, source_z)
        )
        if any(tuple(value.shape[1:]) != (1, 1, 1) or value.shape != source_arrays[0].shape for value in source_arrays):
            raise InterpolationError("sampling-source-mesh", "one_point source coordinates require shape (nel,1,1,1)")
        if not all(np.all(np.isfinite(value)) for value in source_arrays):
            raise InterpolationError("sampling-source-mesh", "source cell centres must be finite")
        self.source_shape = source_arrays[0].shape
        centroids = np.column_stack(tuple(value.reshape(-1) for value in source_arrays))
        element_ids = np.ascontiguousarray(source_element_ids, dtype=np.int64)
        if element_ids.shape != (self.source_shape[0],) or np.unique(element_ids).size != len(element_ids):
            raise InterpolationError("sampling-source-mesh", "source_element_ids must identify the cells uniquely")

        membership = np.ascontiguousarray(source_region_membership, dtype=bool)
        target_regions = np.ascontiguousarray(target_region_mask, dtype=bool)
        if membership.ndim != 2 or membership.shape[1] != len(element_ids) or membership.shape[0] < 1:
            raise InterpolationError("sampling-regions", "source_region_membership must have shape (region,cell)")
        if target_regions.shape != (membership.shape[0], len(self.points)):
            raise InterpolationError("sampling-regions", "target_region_mask must have shape (region,acoustic_point)")
        if np.any(self.active_mask & ~np.any(target_regions, axis=0)):
            raise InterpolationError("sampling-regions", "every active point must lie in at least one active region")
        if np.any(~np.any(membership, axis=0)):
            raise InterpolationError("sampling-regions", "every source cell must belong to at least one region")

        # Sort the cells by element_gid
        source_order = np.argsort(element_ids, kind="stable")
        centroids = centroids[source_order]
        membership = membership[:, source_order]
        assigned = np.empty(len(self.active_indices), dtype=np.int64)
        for row, point_index in enumerate(self.active_indices):
            point = self.points[point_index]
            candidates = np.flatnonzero(np.any(membership[target_regions[:, point_index]], axis=0))
            if candidates.size == 0:
                raise InterpolationError(
                    "sampling-uncovered",
                    f"acoustic point {int(point_index)} has no source cell centre in an active region",
                )
            delta = centroids[candidates] - point
            distance_squared = np.einsum("ij,ij->i", delta, delta)
            # Nearest centre, ties go to the lowest element_gid
            assigned[row] = candidates[int(np.argmin(distance_squared))]
        self._source_indices = np.ascontiguousarray(source_order[assigned])
        self._displacements = np.ascontiguousarray(
            self.points[self.active_indices] - centroids[assigned]
        )

    def sample(
        self,
        fields: Sequence[np.ndarray],
        *,
        gradients: Sequence[np.ndarray] | None,
    ) -> np.ndarray:
        """
        Value of the assigned cell at each active point, linearly extended with the cell gradient when gradients are given.
        """

        local_fields = [np.ascontiguousarray(value, dtype=np.float64) for value in fields]
        for ordinal, field in enumerate(local_fields):
            if field.shape != self.source_shape or not np.all(np.isfinite(field)):
                raise InterpolationError("sampling-fields", f"field {ordinal} must be finite with shape {self.source_shape}")
        if gradients is not None:
            if len(gradients) != len(local_fields):
                raise InterpolationError("sampling-gradients", "one gradient is required for every field")
            gradients = [np.ascontiguousarray(value, dtype=np.float64) for value in gradients]
            for ordinal, gradient in enumerate(gradients):
                if gradient.shape != (self.source_shape[0], 3) or not np.all(np.isfinite(gradient)):
                    raise InterpolationError(
                        "sampling-gradients",
                        f"gradient {ordinal} must be finite with shape {(self.source_shape[0], 3)}",
                    )
        result = np.zeros((len(self.points), len(local_fields)), dtype=np.float64)
        for ordinal, field in enumerate(local_fields):
            values = field.reshape(-1)[self._source_indices]
            if gradients is not None:
                values = values + np.einsum(
                    "ij,ij->i", gradients[ordinal][self._source_indices], self._displacements
                )
            result[self.active_indices, ordinal] = values
        return np.ascontiguousarray(result)
