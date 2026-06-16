"""
Receivers of a run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .data import AcoNekoConfig, ReceiverConfig, ReceiverSet
from .mesh import generate_plane_grid_with_topology


Array = np.ndarray


@dataclass
class ReceiverProvider:
    """
    A class to build the receivers from the configuration.
    """

    config: AcoNekoConfig

    def get_receivers(self) -> ReceiverSet:

        return create_receiver_set(self.config.receiver)


def create_receiver_set(config: ReceiverConfig) -> ReceiverSet:
    if config.type == "point":
        return _point_receivers(config)

    if config.type == "mic_array" and config.method == "from_existing_mesh":
        return _mesh_receivers(config)

    if config.type == "mic_array" and config.method == "from_corners":
        return _corner_receivers(config)

    raise ValueError(f"Unsupported receiver configuration: {config}")


def observer_batch_slices(n_observers: int, observer_batch_size: int | None) -> list[slice]:
    """
    Slices of the receivers in batches of observer_batch_size, one slice if it is None.
    """

    if n_observers < 0:
        raise ValueError("n_observers must be non-negative.")
    if observer_batch_size is None:
        return [slice(0, n_observers)]
    if observer_batch_size < 1:
        raise ValueError("observer_batch_size must be None or >= 1.")

    return [
        slice(start, min(start + observer_batch_size, n_observers))
        for start in range(0, n_observers, observer_batch_size)
    ]


def write_receiver_mesh_hdf5(
    output_file: str | Path,
    receiver_set: ReceiverSet,
    *,
    overwrite: bool = True,
) -> None:
    output_path = Path(output_file)
    mode = "w" if overwrite else "a"
    with h5py.File(output_path, mode) as h5:
        static = h5.require_group("static")
        _replace_dataset(static, "points", np.asarray(receiver_set.points))
        if receiver_set.topology is not None:
            _replace_dataset(static, "topology", np.asarray(receiver_set.topology))


def _point_receivers(config: ReceiverConfig) -> ReceiverSet:
    if config.point is None:
        raise ValueError("receiver.type='point' requires receiver.point.")

    points = _as_points(config.point.receiver_coords, "receiver.point.receiver_coords")
    return ReceiverSet(points=points, topology=None)


def _mesh_receivers(config: ReceiverConfig) -> ReceiverSet:
    if config.from_existing_mesh is None:
        raise ValueError("receiver.method='from_existing_mesh' requires receiver.from_existing_mesh.")

    mesh_file = Path(config.from_existing_mesh.existing_mesh)
    if not mesh_file.exists():
        raise FileNotFoundError(f"Receiver mesh file not found: {mesh_file}")

    with h5py.File(mesh_file, "r") as h5:
        if "static/points" not in h5:
            raise KeyError(f"Receiver mesh '{mesh_file}' is missing /static/points.")
        points = np.asarray(h5["static/points"][:], dtype=float)
        topology = np.asarray(h5["static/topology"][:]) if "static/topology" in h5 else None

    _validate_points(points, f"{mesh_file}:/static/points")
    return ReceiverSet(points=points, topology=topology)


def _corner_receivers(config: ReceiverConfig) -> ReceiverSet:
    if config.from_corners is None:
        raise ValueError("receiver.method='from_corners' requires receiver.from_corners.")

    cfg = config.from_corners
    points, topology = generate_plane_grid_with_topology(
        corner_1=cfg.corner_1,
        corner_2=cfg.corner_2,
        n_1=cfg.n_1,
        n_2=cfg.n_2,
    )
    _validate_points(points, "receiver.from_corners generated points")
    return ReceiverSet(points=points, topology=topology)


def _as_points(value, name: str) -> Array:
    points = np.asarray(value, dtype=float)
    _validate_points(points, name)
    return points


def _validate_points(points: Array, name: str) -> None:
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{name} must have shape (n, 3), got {points.shape}.")
    if points.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one receiver.")
    if not np.all(np.isfinite(points)):
        raise ValueError(f"{name} contains non-finite coordinates.")


def _replace_dataset(group: h5py.Group, name: str, data: Array) -> None:
    if name in group:
        del group[name]
    group.create_dataset(name, data=data)
