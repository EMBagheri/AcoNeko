"""
Plane grids of receivers for a mic array.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import h5py
import numpy as np


Array = np.ndarray


def generate_plane_grid_with_topology(
    corner_1: Iterable[float],
    corner_2: Iterable[float],
    n_1: int,
    n_2: int,
) -> tuple[Array, Array]:
    """
    Generates n_1 by n_2 receiver points between two corners in an axis-aligned plane, with their quadrilateral cells.
    """

    c1 = _vector3(corner_1, "corner_1")
    c2 = _vector3(corner_2, "corner_2")
    n_1 = int(n_1)
    n_2 = int(n_2)
    if n_1 < 2 or n_2 < 2:
        raise ValueError("n_1 and n_2 must both be >= 2 for a quadrilateral microphone plane.")

    constant_axes = np.where(np.isclose(c1, c2, rtol=0.0, atol=1.0e-14))[0]
    if constant_axes.size < 1:
        raise ValueError(
            "Two-corner plane generation requires one unchanged coordinate."
        )

    for preferred_axis in (2, 1, 0):
        if preferred_axis in constant_axes:
            constant_axis = int(preferred_axis)
            break

    varying_axes = [axis for axis in range(3) if axis != constant_axis]
    axis_1, axis_2 = varying_axes

    q1 = np.linspace(c1[axis_1], c2[axis_1], n_1, dtype=float)
    q2 = np.linspace(c1[axis_2], c2[axis_2], n_2, dtype=float)

    points = np.empty((n_1 * n_2, 3), dtype=float)
    idx = 0
    # Points with i fastest along axis_1
    for j in range(n_2):
        for i in range(n_1):
            p = np.empty(3, dtype=float)
            p[constant_axis] = c1[constant_axis]
            p[axis_1] = q1[i]
            p[axis_2] = q2[j]
            points[idx] = p
            idx += 1

    topology = quadrilateral_topology(n_1, n_2)
    return points, topology


def quadrilateral_topology(n_1: int, n_2: int) -> Array:
    """
    Four point indices for each cell of an n_1 by n_2 grid.
    """

    n_1 = int(n_1)
    n_2 = int(n_2)
    if n_1 < 2 or n_2 < 2:
        raise ValueError("n_1 and n_2 must both be >= 2.")

    topology = np.empty(((n_1 - 1) * (n_2 - 1), 4), dtype=np.int64)
    cell = 0
    for j in range(n_2 - 1):
        for i in range(n_1 - 1):
            p0 = j * n_1 + i
            topology[cell] = (p0, p0 + 1, p0 + n_1 + 1, p0 + n_1)
            cell += 1
    return topology


def source_region_mask(points: Array, min_corner, max_corner) -> Array:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (n, 3), got {pts.shape}.")
    min_c = _vector3(min_corner, "min_corner", allow_inf=True)
    max_c = _vector3(max_corner, "max_corner", allow_inf=True)
    if np.any(min_c > max_c):
        raise ValueError("min_corner must be <= max_corner componentwise.")
    return np.all((pts >= min_c) & (pts <= max_c), axis=1)


def save_receiver_mesh_hdf5(
    filename: str | Path,
    points: Array,
    topology: Array | None = None,
    *,
    overwrite: bool = True,
) -> None:
    path = Path(filename)
    if path.parent and str(path.parent) != ".":
        path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "a"
    with h5py.File(path, mode) as h5:
        static = h5.require_group("static")
        _replace_dataset(static, "points", _points_array(points, "points"))
        if topology is not None:
            _replace_dataset(static, "topology", np.asarray(topology, dtype=np.int64))


def load_receiver_mesh_hdf5(filename: str | Path) -> tuple[Array, Array | None]:
    with h5py.File(filename, "r") as h5:
        if "static/points" not in h5:
            raise KeyError(f"{filename} is missing /static/points.")
        points = _points_array(h5["static/points"][:], "static/points")
        topology = np.asarray(h5["static/topology"][:], dtype=np.int64) if "static/topology" in h5 else None
    return points, topology


def _replace_dataset(group: h5py.Group, name: str, data: Array) -> None:
    if name in group:
        del group[name]
    group.create_dataset(name, data=data)


def _points_array(value, name: str) -> Array:
    arr = np.asarray(value, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3), got {arr.shape}.")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one point.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite coordinates.")
    return arr


def _vector3(value, name: str, *, allow_inf: bool = False) -> Array:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,):
        raise ValueError(f"{name} must be a vector of length 3, got shape {arr.shape}.")
    if allow_inf:
        if np.any(np.isnan(arr)):
            raise ValueError(f"{name} contains NaN.")
    elif not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr
