"""
Writes the acoustic mesh and the interpolated nodal loads of every acoustic step to a CFS HDF5 file.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from .errors import InterpolationError
from .mesh import HEXA8, TET4, AcousticMesh, build_acoustic_quadrature, read_cfs_mesh


SOURCE_LOAD = "acouRhsLoad"
SOURCE_DENSITY = "acouRhsLoadDensity"
H_LOAD = "lighthillHLoad"
USER_DATA_GROUP = "UserData/aconeko_interpolated_source"
ELEMENT_TYPE_NAMES = (
    "HEXA20", "HEXA27", "HEXA8", "LINE2", "LINE3", "POINT", "POLYGON", "POLYHEDRON",
    "PYRA13", "PYRA14", "PYRA5", "QUAD4", "QUAD8", "QUAD9", "TET10", "TET4",
    "TRIA3", "TRIA6", "UNDEF", "WEDGE15", "WEDGE18", "WEDGE6",
)
_TEXT = h5py.string_dtype(encoding="ascii")


def nodal_assembly(mesh: AcousticMesh, cell_loads: np.ndarray) -> np.ndarray:
    """
    Adds the cell loads, shape (n_cells, max_nodes), to the nodes, cell by cell.
    """

    loads = np.asarray(cell_loads, dtype=np.float64)
    trailing = loads.shape[2:]
    result = np.zeros((mesh.n_nodes, *trailing), dtype=np.float64)
    for cell_id in range(mesh.n_cells):
        node_count = 4 if int(mesh.types[cell_id]) == TET4 else 8
        for local_node in range(node_count):
            node = int(mesh.connectivity[cell_id, local_node]) - 1
            result[node] += loads[cell_id, local_node]
    return result


def lumped_nodal_volume(mesh: AcousticMesh, order: int) -> np.ndarray:
    """
    Lumped volume of each node from the Gauss weights and shape values of its cells.
    """

    quadrature = build_acoustic_quadrature(mesh, order)
    cell = np.zeros((mesh.n_cells, mesh.max_nodes_per_cell), dtype=np.float64)
    for cell_id in range(mesh.n_cells):
        selection = quadrature.cell_slice(cell_id)
        for point in range(selection.start, selection.stop):
            cell[cell_id] += quadrature.weights[point] * quadrature.shape_values[point]
    return nodal_assembly(mesh, cell)


def _write_mesh(handle: h5py.File, mesh: AcousticMesh) -> None:
    """
    Writes Mesh/Nodes/Coordinates, Mesh/Elements (Connectivity and Types) and Mesh/Regions.
    """
    group = handle.create_group("Mesh")
    group.attrs.create("Dimension", 3, dtype=np.uint32)
    nodes = group.create_group("Nodes")
    nodes.attrs.create("NumNodes", mesh.n_nodes, dtype=np.uint32)
    nodes.create_dataset("Coordinates", data=np.asarray(mesh.coordinates, dtype=np.float64), compression="gzip")
    elements = group.create_group("Elements")
    counts = dict.fromkeys(ELEMENT_TYPE_NAMES, 0)
    counts["HEXA8"] = int(np.count_nonzero(mesh.types == HEXA8))
    counts["TET4"] = int(np.count_nonzero(mesh.types == TET4))
    for name, value in (("Num1DElems", 0), ("Num2DElems", 0), ("Num3DElems", mesh.n_cells), ("NumElems", mesh.n_cells)):
        elements.attrs.create(name, value, dtype=np.uint32)
    for name in ELEMENT_TYPE_NAMES:
        elements.attrs.create(f"Num_{name}", counts[name], dtype=np.uint32)
    elements.attrs.create("QuadraticElems", 0, dtype=np.int32)
    elements.create_dataset("Connectivity", data=np.asarray(mesh.connectivity, dtype=np.uint32), compression="gzip")
    elements.create_dataset("Types", data=np.asarray(mesh.types, dtype=np.int32), compression="gzip")
    regions = group.create_group("Regions")
    for name, cells, region_nodes in mesh.regions:
        region = regions.create_group(name)
        region.attrs.create("Dimension", 3, dtype=np.uint32)
        region.create_dataset("Elements", data=np.asarray(cells, dtype=np.int32), compression="gzip")
        region.create_dataset("Nodes", data=np.asarray(region_nodes, dtype=np.uint32), compression="gzip")
    group.create_group("Groups")


class CfsSourceFile:
    """
    A class to write the acoustic mesh and one result step per call of add to a CFS HDF5 file.
    The steps hold acouRhsLoad, acouRhsLoadDensity and lighthillHLoad, if units names it, on the nodes of each volume region.
    With mesh_file the group Mesh is copied from that file. Otherwise the volume regions of mesh are written.
    """

    def __init__(
        self,
        path: str | Path,
        mesh: AcousticMesh,
        *,
        mesh_file: str | Path | None,
        units: dict[str, str],
        overwrite: bool,
    ):
        self.path = Path(path)
        if self.path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite an existing CFS file: {self.path}")
        self.mesh = mesh
        self.units = dict(units)
        self.times: list[float] = []
        self.orders: list[int] = []
        self.native_sums: list[float] = []
        self._lumped: dict[int, np.ndarray] = {}
        self._handle = h5py.File(self.path, "w")
        try:
            if mesh_file is None:
                _write_mesh(self._handle, mesh)
            else:
                with h5py.File(mesh_file, "r") as source:
                    source.copy("Mesh", self._handle)
            self._handle.create_group("FileInfo")
            self._handle.create_group("UserData")
            # MultiStep_1 with AnalysisType transient
            results = self._handle.create_group("Results/Mesh")
            results.attrs.create("ExternalFiles", 0, dtype=np.int32)
            self._multistep = results.create_group("MultiStep_1")
            self._multistep.attrs.create("AnalysisType", "transient", dtype=_TEXT)
            self._multistep.attrs.create("LastStepNum", 0, dtype=np.int64)
            self._multistep.attrs.create("LastStepValue", 0.0, dtype=np.float64)
            self._steps: list[h5py.Dataset] = []
            # ResultDescription group of each quantity
            for name, unit in self.units.items():
                description = self._multistep.create_group(f"ResultDescription/{name}")
                vector = name == H_LOAD
                description.create_dataset("DOFNames", data=["x", "y", "z"] if vector else ["-"], dtype=_TEXT)
                description.create_dataset("DefinedOn", data=[1], dtype=np.uint32)
                description.create_dataset(
                    "EntityNames", data=[region for region, _, _ in mesh.regions], dtype=_TEXT
                )
                description.create_dataset("EntryType", data=[1], dtype=np.uint32)
                description.create_dataset("NumDOFs", data=[3 if vector else 1], dtype=np.uint32)
                self._steps.append(description.create_dataset(
                    "StepNumbers", shape=(0,), maxshape=(None,), chunks=(1024,), dtype=np.uint32
                ))
                self._steps.append(description.create_dataset(
                    "StepValues", shape=(0,), maxshape=(None,), chunks=(1024,), dtype=np.float64
                ))
                description.create_dataset("Unit", data=unit, dtype=_TEXT)
        except BaseException:
            self._handle.close()
            raise

    def add(self, time: float, load: np.ndarray, *, order: int, native_sum: float, h_load: np.ndarray | None) -> None:
        """
        Writes Step_n with its StepValue and the nodal values of every quantity on each region.
        For acouRhsLoadDensity the load is divided by the lumped nodal volume of the quadrature order.
        """
        load = np.ascontiguousarray(np.asarray(load, dtype=np.float64).reshape(-1))
        if load.shape != (self.mesh.n_nodes,):
            raise InterpolationError(
                "cfs-file-shape",
                f"the load has {load.size} values for {self.mesh.n_nodes} acoustic nodes",
            )
        if not np.all(np.isfinite(load)):
            raise InterpolationError("cfs-file-nonfinite", "nodal load is nonfinite")
        order = int(order)
        # Lumped nodal volume, once per quadrature order
        if order not in self._lumped:
            self._lumped[order] = lumped_nodal_volume(self.mesh, order)
        lumped = self._lumped[order]
        density = np.zeros_like(load)
        positive = lumped > 0.0
        density[positive] = load[positive] / lumped[positive]
        values = {SOURCE_LOAD: load[:, None], SOURCE_DENSITY: density[:, None]}
        if H_LOAD in self.units:
            if h_load is None:
                raise InterpolationError("cfs-file-h", "Lighthill step without h loads")
            values[H_LOAD] = np.ascontiguousarray(h_load, dtype=np.float64).reshape(self.mesh.n_nodes, 3)
        number = len(self.times) + 1
        step = self._multistep.create_group(f"Step_{number}")
        step.attrs.create("StepValue", float(time), dtype=np.float64)
        for name in self.units:
            for region, _cells, nodes in self.mesh.regions:
                step.create_dataset(
                    f"{name}/{region}/Nodes/Real",
                    data=values[name][np.asarray(nodes, dtype=np.int64) - 1],
                    compression="gzip",
                )
        for numbers, step_values in zip(self._steps[::2], self._steps[1::2]):
            for dataset, value in ((numbers, number), (step_values, float(time))):
                dataset.resize((number,))
                dataset[number - 1] = value
        self._multistep.attrs.create("LastStepNum", number, dtype=np.int64)
        self._multistep.attrs.create("LastStepValue", float(time), dtype=np.float64)
        self._handle.flush()
        # Read back and compare byte by byte
        for name in self.units:
            for region, _cells, nodes in self.mesh.regions:
                stored = step[f"{name}/{region}/Nodes/Real"][()]
                expected = values[name][np.asarray(nodes, dtype=np.int64) - 1]
                if stored.tobytes() != np.ascontiguousarray(expected).tobytes():
                    raise InterpolationError("cfs-file-readback", f"{name} on {region} differs on reread")
        self._check_conservation(load, native_sum)
        self.times.append(float(time))
        self.orders.append(order)
        self.native_sums.append(float(native_sum))

    @staticmethod
    def _check_conservation(load: np.ndarray, native: float) -> float:
        scale = max(float(np.sum(np.abs(load))), abs(native), 1.0e-300)
        residual = abs(float(np.sum(load)) - native) / scale
        if residual > 64.0 * np.finfo(np.float64).eps:
            raise InterpolationError(
                "cfs-file-conservation",
                f"nodal load sum differs from the native moments by {residual:.3e}",
            )
        return residual

    def close(self, provenance: dict) -> None:

        if not self.times:
            raise InterpolationError("cfs-file-empty", "no acoustic step to write")
        record = {
            "quantities": sorted(self.units),
            "step_count": len(self.times),
            "quadrature_orders": self.orders,
            "native_moment_sums": self.native_sums,
            **provenance,
        }
        group = self._handle.require_group(USER_DATA_GROUP)
        group.attrs["provenance"] = json.dumps(record, sort_keys=True)
        self._handle.close()

    def abort(self) -> None:

        if self._handle.id.valid:
            self._handle.close()
        self.path.unlink(missing_ok=True)

    def verify(self) -> dict:

        reopened = read_cfs_mesh(self.path)
        if not (
            np.array_equal(reopened.coordinates, self.mesh.coordinates)
            and np.array_equal(reopened.connectivity, self.mesh.connectivity)
        ):
            raise InterpolationError("cfs-file-mesh", "the written mesh differs")
        worst = 0.0
        with h5py.File(self.path, "r") as handle:
            multistep = handle["Results/Mesh/MultiStep_1"]
            if int(multistep.attrs["LastStepNum"]) != len(self.times):
                raise InterpolationError("cfs-file-steps", "the written step count differs")
            for name in self.units:
                stored = multistep[f"ResultDescription/{name}/StepValues"][()]
                if not np.array_equal(stored, np.asarray(self.times, dtype=np.float64)):
                    raise InterpolationError("cfs-file-steps", f"{name} step values differ")
            for number, native in enumerate(self.native_sums, start=1):
                load = np.zeros(self.mesh.n_nodes, dtype=np.float64)
                for region, _cells, nodes in self.mesh.regions:
                    data = multistep[f"Step_{number}/{SOURCE_LOAD}/{region}/Nodes/Real"][()]
                    load[np.asarray(nodes, dtype=np.int64) - 1] = data[:, 0]
                worst = max(worst, self._check_conservation(load, native))
        return {
            "steps": len(self.times),
            "first_time": self.times[0],
            "last_time": self.times[-1],
            "max_relative_nodal_sum_residual": worst,
        }
