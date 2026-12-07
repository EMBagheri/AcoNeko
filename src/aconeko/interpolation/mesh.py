"""
Builds or reads the acoustic mesh and computes the Gauss points of its cells.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import numpy as np
from scipy.spatial import cKDTree

from .errors import InterpolationError


TET4 = 9
HEXA8 = 11
SUPPORTED_ELEMENT_TYPES = (TET4, HEXA8)
GENERATED_REGIONS = ("source_support", "propagation_margin", "pml")
INWARD_STEP = 1.0e-6


def _triple(value: float | Sequence[float], name: str) -> tuple[float, float, float]:
    values = np.asarray(value if not np.isscalar(value) else (value, value, value), dtype=np.float64)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        raise InterpolationError("mesh-config", f"{name} must contain three finite values")
    return tuple(float(item) for item in values)


def _six(value: float | Sequence[float], name: str) -> tuple[float, ...]:
    values = np.asarray(value if not np.isscalar(value) else (value,) * 6, dtype=np.float64)
    if values.shape != (6,) or not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise InterpolationError("mesh-config", f"{name} must contain six finite positive face widths")
    return tuple(float(item) for item in values)


@dataclass(frozen=True)
class StructuredMeshConfig:
    """
    A class to hold the settings of the structured HEXA8 mesh.
    The source box from source_min to source_max gets a propagation margin and a PML on each of its six faces.
    Their thicknesses are given in the order x_min, x_max, y_min, y_max, z_min, z_max.
    """

    source_min: tuple[float, float, float]
    source_max: tuple[float, float, float]
    margins: tuple[float, ...]
    pml: tuple[float, ...]
    f_max: float
    c_min: float
    points_per_wavelength: float
    core_spacing: tuple[float, float, float]
    grading_cap: float
    grading_growth: float | None = None

    def __post_init__(self) -> None:
        lower = _triple(self.source_min, "source_min")
        upper = _triple(self.source_max, "source_max")
        if np.any(np.asarray(lower) >= np.asarray(upper)):
            raise InterpolationError("mesh-config", "source_min must be strictly below source_max")
        margins = _six(self.margins, "margins")
        pml = _six(self.pml, "pml")
        spacing = _triple(self.core_spacing, "core_spacing")
        scalar = np.asarray(
            (self.f_max, self.c_min, self.points_per_wavelength, self.grading_cap),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(scalar)) or np.any(scalar <= 0.0):
            raise InterpolationError("mesh-config", "frequency, sound speed, PPW, and grading cap must be positive")
        if self.grading_cap < 1.0:
            raise InterpolationError("mesh-config", "grading_cap must be at least one")
        growth = self.grading_cap if self.grading_growth is None else float(self.grading_growth)
        if not np.isfinite(growth) or growth < 1.0 or growth > self.grading_cap:
            raise InterpolationError("mesh-config", "grading_growth must lie in [1, grading_cap]")
        if np.any(np.asarray(spacing) <= 0.0):
            raise InterpolationError("mesh-config", "core_spacing must be positive")
        object.__setattr__(self, "source_min", lower)
        object.__setattr__(self, "source_max", upper)
        object.__setattr__(self, "margins", margins)
        object.__setattr__(self, "pml", pml)
        object.__setattr__(self, "core_spacing", spacing)
        object.__setattr__(self, "grading_growth", growth)

    @property
    def wavelength_spacing_limit(self) -> float:
        return float(self.c_min) / (float(self.points_per_wavelength) * float(self.f_max))


@dataclass(frozen=True)
class AcousticMesh:
    """
    TET4 and HEXA8 volume cells of the acoustic mesh with their regions.

    Parameters
    ----------
    coordinates : ndarray
        Node coordinates, shape (n_nodes, 3).
    connectivity : ndarray
        One-based node numbers of each cell, padded with zeros.
    types : ndarray
        TET4 or HEXA8 type of each cell.
    regions : tuple
        Name, one-based cell numbers and one-based node numbers of each volume region.
    """

    coordinates: np.ndarray
    connectivity: np.ndarray
    types: np.ndarray
    regions: tuple[tuple[str, np.ndarray, np.ndarray], ...]

    @property
    def n_nodes(self) -> int:
        return int(self.coordinates.shape[0])

    @property
    def n_cells(self) -> int:
        return int(self.connectivity.shape[0])

    @property
    def max_nodes_per_cell(self) -> int:
        return int(self.connectivity.shape[1])


@dataclass(frozen=True)
class AcousticQuadrature:
    points: np.ndarray
    weights: np.ndarray
    shape_values: np.ndarray
    cell_ids: np.ndarray
    cell_offsets: np.ndarray
    order: int

    def cell_slice(self, cell_id: int) -> slice:
        return slice(int(self.cell_offsets[cell_id]), int(self.cell_offsets[cell_id + 1]))


def _geometric_widths(length: float, inner_width: float, growth: float) -> np.ndarray:

    length = float(length)
    count = max(1, int(math.ceil(length / (inner_width * growth))))
    width = length / count
    if width < inner_width / growth or width > inner_width * growth:
        raise InterpolationError(
            "mesh-grading",
            "zone thickness cannot meet the adjacent-cell grading cap",
        )
    return np.full(count, width, dtype=np.float64)


def _axis_lattice(
    lower: float,
    upper: float,
    core_h: float,
    margin_low: float,
    margin_high: float,
    pml_low: float,
    pml_high: float,
    growth: float,
) -> np.ndarray:
    core_count = max(1, int(math.ceil((upper - lower) / core_h)))
    core = np.linspace(lower, upper, core_count + 1, dtype=np.float64)
    actual_h = float(np.max(np.diff(core)))

    low_margin = _geometric_widths(margin_low, actual_h, growth)
    low_pml = _geometric_widths(pml_low, float(low_margin[-1]), growth)
    high_margin = _geometric_widths(margin_high, actual_h, growth)
    high_pml = _geometric_widths(pml_high, float(high_margin[-1]), growth)

    low_outward = np.concatenate((low_margin, low_pml))
    high_outward = np.concatenate((high_margin, high_pml))
    low = lower - np.cumsum(low_outward)
    high = upper + np.cumsum(high_outward)
    lattice = np.concatenate((low[::-1], core, high))
    lattice = np.unique(lattice)
    if np.any(np.diff(lattice) <= 0.0):
        raise InterpolationError("mesh-lattice", "generated lattice is not strictly monotone")
    return np.ascontiguousarray(lattice)


def _region_triplets(
    coordinates: np.ndarray, connectivity: np.ndarray, config: StructuredMeshConfig
) -> tuple[tuple[str, np.ndarray, np.ndarray], ...]:
    centroids = np.mean(coordinates[connectivity[:, :8] - 1], axis=1)
    lower = np.asarray(config.source_min)
    upper = np.asarray(config.source_max)
    margin_lower = lower - np.asarray((config.margins[0], config.margins[2], config.margins[4]))
    margin_upper = upper + np.asarray((config.margins[1], config.margins[3], config.margins[5]))
    in_source = np.all((centroids >= lower) & (centroids <= upper), axis=1)
    in_margin_box = np.all((centroids >= margin_lower) & (centroids <= margin_upper), axis=1)
    masks = (
        (GENERATED_REGIONS[0], in_source),
        (GENERATED_REGIONS[1], ~in_source & in_margin_box),
        (GENERATED_REGIONS[2], ~in_margin_box),
    )
    result: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, mask in masks:
        elements = np.flatnonzero(mask).astype(np.int32) + 1
        if elements.size == 0:
            raise InterpolationError("mesh-region", f"generated region '{name}' is empty")
        nodes = np.unique(connectivity[elements - 1, :8]).astype(np.uint32)
        result.append((name, elements, nodes))
    return tuple(result)


TET4_FACES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
HEXA8_FACES = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _hex_shape(reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, s, t = reference
    signs = np.asarray(
        ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
         (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)),
        dtype=np.float64,
    )
    values = 0.125 * (1 + signs[:, 0] * r) * (1 + signs[:, 1] * s) * (1 + signs[:, 2] * t)
    derivatives = np.empty((8, 3), dtype=np.float64)
    derivatives[:, 0] = 0.125 * signs[:, 0] * (1 + signs[:, 1] * s) * (1 + signs[:, 2] * t)
    derivatives[:, 1] = 0.125 * signs[:, 1] * (1 + signs[:, 0] * r) * (1 + signs[:, 2] * t)
    derivatives[:, 2] = 0.125 * signs[:, 2] * (1 + signs[:, 0] * r) * (1 + signs[:, 1] * s)
    return values, derivatives


def _check_cells(coordinates: np.ndarray, connectivity: np.ndarray, kinds: np.ndarray) -> None:

    for kind, node_count, faces in ((TET4, 4, TET4_FACES), (HEXA8, 8, HEXA8_FACES)):
        cells = np.flatnonzero(kinds == kind)
        if cells.size == 0:
            continue
        nodes = connectivity[cells, :node_count]
        ordered = np.sort(nodes, axis=1)
        invalid = (
            np.any(nodes < 1, axis=1)
            | np.any(nodes > coordinates.shape[0], axis=1)
            | np.any(ordered[:, 1:] == ordered[:, :-1], axis=1)
        )
        if np.any(invalid):
            raise InterpolationError(
                "mesh-connectivity", f"cell {int(cells[np.argmax(invalid)])} has invalid one-based connectivity"
            )
        padded = np.any(connectivity[cells, node_count:] != 0, axis=1)
        if np.any(padded):
            raise InterpolationError(
                "mesh-connectivity",
                f"cell {int(cells[np.argmax(padded)])} has nonzero padding after its linear nodes",
            )
        corners = coordinates[nodes - 1]
        if kind == TET4:
            determinants = np.linalg.det(np.stack(
                (corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 0]),
                axis=2,
            ))
            if not np.all(np.isfinite(determinants)) or np.any(determinants <= 0.0):
                raise InterpolationError("mesh-orientation", "TET4 has nonpositive signed volume/orientation")
        else:
            gauss, _ = np.polynomial.legendre.leggauss(2)
            check_axis = np.unique(np.concatenate(((-1.0, 0.0, 1.0), gauss)))
            for reference in np.asarray(
                np.meshgrid(check_axis, check_axis, check_axis, indexing="ij")
            ).reshape(3, -1).T:
                _, derivatives = _hex_shape(reference)
                determinants = np.linalg.det(np.einsum("cai,aj->cij", corners, derivatives))
                if not np.all(np.isfinite(determinants)) or np.any(determinants <= 0.0):
                    raise InterpolationError("mesh-jacobian", "HEXA8 has a nonpositive quadrature Jacobian")
        face_nodes = np.sort(nodes[:, np.asarray(faces)].reshape(-1, len(faces[0])), axis=1)
        unique, counts = np.unique(face_nodes, axis=0, return_counts=True)
        if np.any(counts > 2):
            raise InterpolationError(
                "mesh-shared-face", f"non-manifold shared face {tuple(int(value) for value in unique[np.argmax(counts > 2)])}"
            )


def validate_acoustic_mesh(
    coordinates: np.ndarray,
    connectivity: np.ndarray,
    types: np.ndarray,
    regions: Iterable[tuple[str, np.ndarray, np.ndarray]],
    *,
    source_bounds: tuple[Sequence[float], Sequence[float]] | None = None,
) -> AcousticMesh:
    """
    Creates the AcousticMesh from the cell arrays and the volume regions after checking them, optionally against the source box given by source_bounds.
    """

    xyz = np.ascontiguousarray(coordinates, dtype=np.float64)
    conn_raw = np.asarray(connectivity)
    kinds = np.ascontiguousarray(types, dtype=np.int32).reshape(-1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] < 4 or not np.all(np.isfinite(xyz)):
        raise InterpolationError("mesh-coordinates", "mesh coordinates must have finite shape (n,3)")
    if np.unique(xyz, axis=0).shape[0] != xyz.shape[0]:
        raise InterpolationError("mesh-coordinates", "mesh coordinates must be unique")
    if conn_raw.ndim != 2 or conn_raw.shape[0] != kinds.size or conn_raw.shape[1] < 4:
        raise InterpolationError("mesh-connectivity", "connectivity must have one zero-padded row per element")
    if not np.issubdtype(conn_raw.dtype, np.integer):
        if not np.all(np.isfinite(conn_raw)) or not np.array_equal(conn_raw, np.rint(conn_raw)):
            raise InterpolationError("mesh-connectivity", "connectivity must contain integer one-based IDs")
    conn = np.ascontiguousarray(conn_raw, dtype=np.int64)
    unsupported = sorted(set(int(value) for value in kinds) - set(SUPPORTED_ELEMENT_TYPES))
    if unsupported:
        labels = {10: "TET10", 12: "HEXA20", 13: "HEXA27", 16: "WEDGE6", 17: "WEDGE15", 18: "WEDGE18"}
        rendered = ", ".join(labels.get(value, str(value)) for value in unsupported)
        raise InterpolationError("mesh-element-type", f"unsupported acoustic element type(s): {rendered}, volume regions may hold TET4 and HEXA8 only")
    if np.any(kinds == HEXA8) and conn_raw.shape[1] < 8:
        raise InterpolationError(
            "mesh-connectivity", "HEXA8 connectivity requires eight one-based node columns"
        )

    _check_cells(xyz, conn, kinds)

    canonical_regions: list[tuple[str, np.ndarray, np.ndarray]] = []
    covered = np.zeros(kinds.size, dtype=np.int64)
    names: set[str] = set()
    for name, elements_raw, nodes_raw in regions:
        if not isinstance(name, str) or not name or name in names:
            raise InterpolationError("mesh-region", "mesh region names must be nonempty and unique")
        names.add(name)
        elements = np.ascontiguousarray(elements_raw, dtype=np.int64).reshape(-1)
        nodes = np.ascontiguousarray(nodes_raw, dtype=np.int64).reshape(-1)
        if elements.size == 0 or nodes.size == 0 or np.any(elements < 1) or np.any(elements > kinds.size):
            raise InterpolationError("mesh-region", f"region '{name}' has invalid one-based element IDs")
        if np.any(nodes < 1) or np.any(nodes > xyz.shape[0]):
            raise InterpolationError("mesh-region", f"region '{name}' has invalid one-based node IDs")
        if not np.array_equal(elements, np.unique(elements)) or not np.array_equal(nodes, np.unique(nodes)):
            raise InterpolationError("mesh-region", f"region '{name}' IDs must be sorted and unique")
        required_nodes = np.unique(conn[elements - 1][conn[elements - 1] > 0])
        if not np.array_equal(nodes, required_nodes):
            raise InterpolationError("mesh-region", f"region '{name}' node IDs do not exactly cover its elements")
        covered[elements - 1] += 1
        canonical_regions.append((name, elements, nodes))
    if np.any(covered == 0):
        raise InterpolationError("mesh-region", "mesh regions do not cover every volume element")
    # Generated regions first, then the others by name
    rank = {name: index for index, name in enumerate(GENERATED_REGIONS)}
    canonical_regions.sort(key=lambda item: (rank.get(item[0], len(rank)), item[0]))

    if source_bounds is not None:
        lower = np.asarray(source_bounds[0], dtype=np.float64)
        upper = np.asarray(source_bounds[1], dtype=np.float64)
        if (
            lower.shape != (3,)
            or upper.shape != (3,)
            or not np.all(np.isfinite(lower))
            or not np.all(np.isfinite(upper))
            or np.any(lower >= upper)
        ):
            raise InterpolationError("mesh-source-support", "source bounds must be ordered finite triples")
        support = next(
            (item for item in canonical_regions if item[0] == "source_support"), None
        )
        if support is None:
            raise InterpolationError(
                "mesh-source-support", "source bounds require a source_support region"
            )
        support_xyz = xyz[support[2] - 1]
        tolerance = 256.0 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(xyz))))
        if np.any(np.min(support_xyz, axis=0) > lower + tolerance) or np.any(np.max(support_xyz, axis=0) < upper - tolerance):
            raise InterpolationError("mesh-source-support", "source_support region does not contain the complete damped source bounds")
        support_cells = np.asarray(support[1], dtype=np.int64) - 1
        probe_axes = tuple(
            np.asarray((lower[axis], 0.5 * (lower[axis] + upper[axis]), upper[axis]))
            for axis in range(3)
        )
        support_mesh = AcousticMesh(xyz, conn, kinds, ())
        for probe in np.asarray(
            np.meshgrid(*probe_axes, indexing="ij"), dtype=np.float64
        ).reshape(3, -1).T:
            if not any(
                _point_in_cell(support_mesh, int(cell), probe, tolerance)
                for cell in support_cells
            ):
                rendered = ",".join(f"{value:.17g}" for value in probe)
                raise InterpolationError(
                    "mesh-source-support",
                    "source_support region does not contain the complete damped "
                    f"source bounds, uncovered probe=({rendered})",
                )

    return AcousticMesh(xyz, conn, kinds, tuple(canonical_regions))


def generate_structured_mesh(config: StructuredMeshConfig) -> AcousticMesh:
    """
    Generates a HEXA8 lattice of the source box, together with the propagation margins and the PML, based on one node array per axis.
    Each cell centroid decides between source_support, propagation_margin and pml.
    """

    h_limit = config.wavelength_spacing_limit
    core_h = np.minimum(np.asarray(config.core_spacing), h_limit)
    axes: list[np.ndarray] = []
    for axis in range(3):
        lattice = _axis_lattice(
            config.source_min[axis], config.source_max[axis], float(core_h[axis]),
            config.margins[2 * axis], config.margins[2 * axis + 1],
            config.pml[2 * axis], config.pml[2 * axis + 1],
            float(config.grading_growth),
        )
        axes.append(lattice)
    nx, ny, nz = (len(axis) for axis in axes)
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    coordinates = np.column_stack((xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)))
    k, j, i = np.meshgrid(
        np.arange(nz - 1), np.arange(ny - 1), np.arange(nx - 1), indexing="ij"
    )
    n0 = (k * (nx * ny) + j * nx + i).reshape(-1)
    n1 = n0 + 1
    n2 = n0 + 1 + nx
    n3 = n0 + nx
    layer = nx * ny
    connectivity = np.column_stack(
        (n0, n1, n2, n3, n0 + layer, n1 + layer, n2 + layer, n3 + layer)
    ).astype(np.int64) + 1
    types = np.full(connectivity.shape[0], HEXA8, dtype=np.int32)
    triplets = _region_triplets(coordinates, connectivity, config)
    mesh = validate_acoustic_mesh(
        coordinates,
        connectivity,
        types,
        triplets,
        source_bounds=(config.source_min, config.source_max),
    )
    # Check the cell sizes of each axis
    for axis, lattice in enumerate(axes):
        widths = np.diff(lattice)
        lo, hi = config.source_min[axis], config.source_max[axis]
        core_mask = (lattice[:-1] >= lo) & (lattice[1:] <= hi)
        if np.max(widths[core_mask]) > h_limit * (1.0 + 64.0 * np.finfo(np.float64).eps):
            raise InterpolationError("mesh-wavelength", "generated core violates the points-per-wavelength rule")
        ratios = np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:])
        if np.any(ratios > config.grading_cap * (1.0 + 128.0 * np.finfo(np.float64).eps)):
            raise InterpolationError("mesh-grading", f"axis {axis} exceeds the adjacent-cell grading cap")
    return mesh


def read_cfs_mesh(path: str | Path) -> AcousticMesh:
    """
    Reads the volume regions (Dimension 3) of a CFS HDF5 mesh file and renumbers their cells.
    """

    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(target)
    with h5py.File(target, "r") as handle:
        try:
            coordinates = np.asarray(handle["Mesh/Nodes/Coordinates"][()], dtype=np.float64)
            connectivity = np.asarray(handle["Mesh/Elements/Connectivity"][()])
            types = np.asarray(handle["Mesh/Elements/Types"][()])
            regions = [
                (
                    str(name),
                    np.asarray(group["Elements"][()], dtype=np.int64).reshape(-1),
                    np.asarray(group["Nodes"][()], dtype=np.int64).reshape(-1),
                )
                for name, group in handle["Mesh/Regions"].items()
                if int(group.attrs["Dimension"]) == 3
            ]
        except KeyError as exc:
            raise InterpolationError("mesh-file", f"{target} is not a CFS HDF5 mesh: {exc}") from exc
    if not regions:
        raise InterpolationError("mesh-region", f"{target} has no volume region")
    elements = np.unique(np.concatenate([item[1] for item in regions]))
    if np.any(elements < 1) or np.any(elements > types.size):
        raise InterpolationError("mesh-region", "volume regions hold invalid one-based element numbers")
    cell_numbers = np.zeros(types.size + 1, dtype=np.int64)
    cell_numbers[elements] = np.arange(1, elements.size + 1)
    return validate_acoustic_mesh(
        coordinates,
        connectivity[elements - 1],
        types[elements - 1],
        [(name, cell_numbers[members], nodes) for name, members, nodes in regions],
    )


def build_acoustic_quadrature(mesh: AcousticMesh, order: int) -> AcousticQuadrature:
    """
    Computes the Gauss points, weights and shape values of all cells.
    TET4 cells use the collapsed (Duffy) rule and HEXA8 cells the tensor rule.
    """

    order = int(order)
    if order < 1:
        raise InterpolationError("quadrature-order", "quadrature order must be positive")
    line_nodes, line_weights = np.polynomial.legendre.leggauss(order)
    unit_nodes = 0.5 * (line_nodes + 1.0)
    unit_weights = 0.5 * line_weights
    per_cell = np.full(mesh.n_cells, order**3, dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(per_cell))).astype(np.int64)
    total = int(offsets[-1])
    points = np.empty((total, 3), dtype=np.float64)
    weights = np.empty(total, dtype=np.float64)
    shapes = np.zeros((total, mesh.max_nodes_per_cell), dtype=np.float64)
    for kind in (TET4, HEXA8):
        cells = np.flatnonzero(mesh.types == kind)
        if cells.size == 0:
            continue
        node_count = 4 if kind == TET4 else 8
        corners = mesh.coordinates[mesh.connectivity[cells, :node_count] - 1]
        rows = offsets[cells][:, None] + np.arange(order**3)[None, :]
        if kind == TET4:
            derivatives = np.asarray(((-1, -1, -1), (1, 0, 0), (0, 1, 0), (0, 0, 1)), dtype=np.float64)
            determinants = np.linalg.det(np.matmul(corners.transpose(0, 2, 1), derivatives))
            bad = np.flatnonzero(~(determinants > 0.0))
            if bad.size:
                raise InterpolationError("quadrature-jacobian", f"cell {int(cells[bad[0]])} TET4 determinant is nonpositive")
            point = 0
            for iu, u in enumerate(unit_nodes):
                for iv, v in enumerate(unit_nodes):
                    for iw, w in enumerate(unit_nodes):
                        reference = np.asarray((u, (1.0 - u) * v, (1.0 - u) * (1.0 - v) * w))
                        shape = np.asarray((1.0 - np.sum(reference), *reference), dtype=np.float64)
                        reference_weight = unit_weights[iu] * unit_weights[iv] * unit_weights[iw] * (1.0 - u) ** 2 * (1.0 - v)
                        points[rows[:, point]] = np.matmul(shape, corners)
                        weights[rows[:, point]] = reference_weight * determinants
                        shapes[rows[:, point], :4] = shape
                        point += 1
        else:
            references = np.asarray(np.meshgrid(line_nodes, line_nodes, line_nodes, indexing="ij")).reshape(3, -1).T
            reference_weights = (
                line_weights[:, None, None] * line_weights[None, :, None] * line_weights[None, None, :]
            ).reshape(-1)
            for point, (reference, reference_weight) in enumerate(zip(references, reference_weights)):
                shape, derivatives = _hex_shape(reference)
                determinants = np.linalg.det(np.matmul(corners.transpose(0, 2, 1), derivatives))
                bad = np.flatnonzero(~(np.isfinite(determinants) & (determinants > 0.0)))
                if bad.size:
                    raise InterpolationError("quadrature-jacobian", f"cell {int(cells[bad[0]])} HEXA8 determinant is nonpositive")
                points[rows[:, point]] = np.matmul(shape, corners)
                weights[rows[:, point]] = reference_weight * determinants
                shapes[rows[:, point], :8] = shape
    result = AcousticQuadrature(
        points,
        weights,
        shapes,
        np.repeat(np.arange(mesh.n_cells, dtype=np.int64), per_cell),
        offsets,
        order,
    )
    if np.any(result.weights <= 0.0):
        raise InterpolationError("quadrature-jacobian", "acoustic quadrature has nonpositive weights/Jacobians")
    return result


def _point_in_cell(mesh: AcousticMesh, cell_id: int, point: np.ndarray, tolerance: float) -> bool:
    kind = int(mesh.types[cell_id])
    node_count = 4 if kind == TET4 else 8
    coordinates = mesh.coordinates[mesh.connectivity[cell_id, :node_count] - 1]
    if kind == TET4:
        matrix = np.column_stack((coordinates[1] - coordinates[0], coordinates[2] - coordinates[0], coordinates[3] - coordinates[0]))
        reference = np.linalg.solve(matrix, point - coordinates[0])
        barycentric = np.asarray((1.0 - np.sum(reference), *reference))
        return bool(np.all(barycentric >= -tolerance) and np.all(barycentric <= 1.0 + tolerance))
    reference = np.zeros(3, dtype=np.float64)
    scale = max(1.0, float(np.max(np.linalg.norm(coordinates - point, axis=1))))
    for _ in range(50):
        shape, derivatives = _hex_shape(reference)
        residual = shape @ coordinates - point
        if np.linalg.norm(residual, ord=np.inf) <= tolerance * scale:
            break
        jacobian = coordinates.T @ derivatives
        try:
            reference -= np.linalg.solve(jacobian, residual)
        except np.linalg.LinAlgError:
            return False
    shape, _ = _hex_shape(reference)
    residual = shape @ coordinates - point
    return bool(
        np.linalg.norm(residual, ord=np.inf) <= tolerance * scale
        and np.all(reference >= -1.0 - tolerance)
        and np.all(reference <= 1.0 + tolerance)
    )


def donor_to_cell_ownership(
    mesh: AcousticMesh,
    points: np.ndarray,
    point_ids: Sequence[int],
    element_centres: np.ndarray,
    *,
    tolerance: float = 512.0 * np.finfo(np.float64).eps,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Finds the acoustic cells that contain each CFD point.
    A point held by several cells is moved a small step toward the center of its element, the cells that still hold it share it equally.

    Returns
    -------
    tuple of ndarray
        Index of the point, zero-based index of the cell and share of each pair.
    """

    xyz = np.ascontiguousarray(points, dtype=np.float64)
    ids = np.asarray(point_ids, dtype=np.int64)
    element_xyz = np.ascontiguousarray(element_centres, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or ids.shape != (len(xyz),) or element_xyz.shape != xyz.shape:
        raise InterpolationError("donor-ownership", "donor points/IDs have inconsistent shapes")
    bounds_min = np.empty((mesh.n_cells, 3), dtype=np.float64)
    bounds_max = np.empty_like(bounds_min)
    for kind, node_count in ((TET4, 4), (HEXA8, 8)):
        cells = np.flatnonzero(mesh.types == kind)
        corners = mesh.coordinates[mesh.connectivity[cells, :node_count] - 1]
        bounds_min[cells] = np.min(corners, axis=1)
        bounds_max[cells] = np.max(corners, axis=1)
    centres = 0.5 * (bounds_min + bounds_max)
    radius = float(np.max(np.linalg.norm(bounds_max - bounds_min, axis=1))) * 0.5 + 4.0 * tolerance
    nearby = cKDTree(centres).query_ball_point(xyz, radius)
    donors: list[int] = []
    owners: list[int] = []
    shares: list[float] = []
    for point_index, point in enumerate(xyz):
        candidates = np.asarray(sorted(nearby[point_index]), dtype=np.int64)
        candidates = candidates[
            np.all(point >= bounds_min[candidates] - tolerance, axis=1)
            & np.all(point <= bounds_max[candidates] + tolerance, axis=1)
        ]
        hits = [int(cell) for cell in candidates if _point_in_cell(mesh, int(cell), point, tolerance)]
        if not hits:
            coordinate = ",".join(f"{value:.17g}" for value in point)
            raise InterpolationError(
                "donor-coverage",
                f"donor point_id={int(ids[point_index])} coordinate=({coordinate}) has no acoustic-cell owner",
            )
        if len(hits) > 1:
            moved = point + INWARD_STEP * (element_xyz[point_index] - point)
            hits = [cell for cell in hits if _point_in_cell(mesh, cell, moved, tolerance)] or hits
        donors.extend([point_index] * len(hits))
        owners.extend(hits)
        shares.extend([1.0 / len(hits)] * len(hits))
    return (
        np.asarray(donors, dtype=np.int64),
        np.asarray(owners, dtype=np.int64),
        np.asarray(shares, dtype=np.float64),
    )
