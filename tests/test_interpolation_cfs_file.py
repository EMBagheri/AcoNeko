"""
Checks the acoustic mesh and the CFS HDF5 file of the nodal loads.
"""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from aconeko.interpolation.mesh import (
    GENERATED_REGIONS,
    HEXA8,
    StructuredMeshConfig,
    generate_structured_mesh,
    read_cfs_mesh,
    validate_acoustic_mesh,
)
from aconeko.interpolation.writer import (
    H_LOAD,
    SOURCE_DENSITY,
    SOURCE_LOAD,
    USER_DATA_GROUP,
    CfsSourceFile,
    lumped_nodal_volume,
)


UNITS = {SOURCE_LOAD: "Pa*m", SOURCE_DENSITY: "Pa/m^2", H_LOAD: "Pa*m^2"}


def _mesh_config(**changes):
    values = dict(
        source_min=(-1.0, -0.5, -0.5),
        source_max=(1.0, 0.5, 0.5),
        margins=(0.5,) * 6,
        pml=(0.4,) * 6,
        f_max=50.0,
        c_min=343.0,
        points_per_wavelength=10.0,
        core_spacing=(0.25, 0.25, 0.25),
        grading_cap=1.25,
    )
    values.update(changes)
    return StructuredMeshConfig(**values)


def test_structured_mesh_regions_spacing_and_grading():
    config = _mesh_config()
    mesh = generate_structured_mesh(config)
    assert [name for name, _, _ in mesh.regions] == list(GENERATED_REGIONS)
    cells = np.concatenate([elements for _, elements, _ in mesh.regions])
    assert np.array_equal(np.sort(cells), np.arange(1, mesh.n_cells + 1))
    centroids = mesh.coordinates[mesh.connectivity - 1].mean(axis=1)
    support = mesh.regions[0][1] - 1
    assert np.all(centroids[support] >= np.asarray(config.source_min))
    assert np.all(centroids[support] <= np.asarray(config.source_max))
    for axis in range(3):
        lattice = np.unique(mesh.coordinates[:, axis])
        widths = np.diff(lattice)
        core = (lattice[:-1] >= config.source_min[axis]) & (lattice[1:] <= config.source_max[axis])
        assert np.max(widths[core]) <= config.wavelength_spacing_limit * (1.0 + 1.0e-12)
        assert np.max(np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:])) <= 1.25 + 1.0e-12


def test_lumped_nodal_volume_is_the_cell_volume():
    corners = np.asarray(
        ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)),
        dtype=np.float64,
    )
    mesh = validate_acoustic_mesh(
        corners, np.arange(1, 9)[None, :], np.asarray([HEXA8]), [("volume", np.asarray([1]), np.arange(1, 9))]
    )
    for order in (2, 4):
        lumped = lumped_nodal_volume(mesh, order)
        np.testing.assert_allclose(np.sum(lumped), 8.0, rtol=0, atol=1e-13)
        np.testing.assert_allclose(lumped, 1.0, rtol=0, atol=1e-13)


def _write(path, mesh, steps, *, mesh_file=None, units=UNITS):
    writer = CfsSourceFile(path, mesh, mesh_file=mesh_file, units=units, overwrite=False)
    for time, load, h_load in steps:
        writer.add(time, load, order=2, native_sum=float(np.sum(load)), h_load=h_load)
    writer.close({"source_kind": "test"})
    return writer.verify()


def test_written_file_has_the_opencfs_layout_and_reads_back(tmp_path):
    mesh = generate_structured_mesh(_mesh_config())
    rng = np.random.default_rng(1)
    times = 2.5 + 0.125 * np.arange(3)
    loads = rng.standard_normal((3, mesh.n_nodes))
    h_loads = rng.standard_normal((3, mesh.n_nodes, 3))
    path = tmp_path / "sources.cfs"
    check = _write(path, mesh, zip(times, loads, h_loads))
    assert check["steps"] == 3
    assert check["max_relative_nodal_sum_residual"] <= 64.0 * np.finfo(np.float64).eps
    lumped = lumped_nodal_volume(mesh, 2)
    with h5py.File(path, "r") as handle:
        assert handle["Mesh"].attrs["Dimension"] == 3
        assert handle["Mesh/Elements"].attrs["NumElems"] == mesh.n_cells
        assert handle["Mesh/Elements/Connectivity"].dtype == np.uint32
        assert handle["Mesh/Elements/Types"].dtype == np.int32
        np.testing.assert_array_equal(handle["Mesh/Nodes/Coordinates"][()], mesh.coordinates)
        np.testing.assert_array_equal(handle["Mesh/Elements/Connectivity"][()], mesh.connectivity)
        multistep = handle["Results/Mesh/MultiStep_1"]
        assert handle["Results/Mesh"].attrs["ExternalFiles"] == 0
        assert multistep.attrs["AnalysisType"] == "transient"
        assert multistep.attrs["LastStepNum"] == 3
        assert multistep.attrs["LastStepValue"] == times[-1]
        for name, components in ((SOURCE_LOAD, 1), (SOURCE_DENSITY, 1), (H_LOAD, 3)):
            description = multistep[f"ResultDescription/{name}"]
            assert description["DefinedOn"][()].tolist() == [1]
            assert description["NumDOFs"][()].tolist() == [components]
            assert description["StepNumbers"][()].tolist() == [1, 2, 3]
            np.testing.assert_array_equal(description["StepValues"][()], times)
            assert [item.decode() for item in description["EntityNames"][()]] == list(GENERATED_REGIONS)
            assert description["Unit"][()].decode() == UNITS[name]
        for step in range(3):
            group = multistep[f"Step_{step + 1}"]
            assert group.attrs["StepValue"] == times[step]
            for region, _, nodes in mesh.regions:
                index = nodes - 1
                np.testing.assert_array_equal(group[f"{SOURCE_LOAD}/{region}/Nodes/Real"][()][:, 0], loads[step, index])
                np.testing.assert_array_equal(group[f"{H_LOAD}/{region}/Nodes/Real"][()], h_loads[step, index])
                np.testing.assert_allclose(
                    group[f"{SOURCE_DENSITY}/{region}/Nodes/Real"][()][:, 0] * lumped[index],
                    loads[step, index],
                    rtol=1.0e-14,
                )
        record = json.loads(handle[USER_DATA_GROUP].attrs["provenance"])
        assert record["step_count"] == 3 and record["quadrature_orders"] == [2, 2, 2]
    reread = read_cfs_mesh(path)
    np.testing.assert_array_equal(reread.coordinates, mesh.coordinates)
    np.testing.assert_array_equal(reread.connectivity, mesh.connectivity)
    for (name, cells, nodes), (rename, recells, renodes) in zip(sorted(mesh.regions), sorted(reread.regions)):
        assert name == rename
        np.testing.assert_array_equal(cells, recells)
        np.testing.assert_array_equal(nodes, renodes)


def test_supplied_mesh_keeps_surface_regions_and_node_groups(tmp_path):
    volume = generate_structured_mesh(_mesh_config())
    supplied = tmp_path / "supplied.cfs"
    _write(supplied, volume, [(0.0, np.zeros(volume.n_nodes), None)], units={SOURCE_LOAD: "Pa*m", SOURCE_DENSITY: "Pa/m^2"})
    face = volume.connectivity[:1, :4]
    with h5py.File(supplied, "r+") as handle:
        del handle["Results"]
        elements = handle["Mesh/Elements"]
        connectivity = np.vstack((elements["Connectivity"][()], np.pad(face, ((0, 0), (0, 4)))))
        types = np.append(elements["Types"][()], 6)
        del elements["Connectivity"], elements["Types"]
        elements.create_dataset("Connectivity", data=connectivity.astype(np.uint32))
        elements.create_dataset("Types", data=types.astype(np.int32))
        elements.attrs["NumElems"] = np.uint32(len(types))
        surface = handle["Mesh/Regions"].create_group("wall")
        surface.attrs["Dimension"] = np.uint32(2)
        surface.create_dataset("Elements", data=np.asarray([len(types)], dtype=np.int32))
        surface.create_dataset("Nodes", data=np.sort(face[0]).astype(np.uint32))
        group = handle["Mesh/Groups"].create_group("microphone")
        group.attrs["Dimension"] = np.uint32(0)
        group.create_dataset("Nodes", data=np.asarray([1], dtype=np.uint32))
    mesh = read_cfs_mesh(supplied)
    assert mesh.n_cells == volume.n_cells
    assert sorted(name for name, _, _ in mesh.regions) == sorted(GENERATED_REGIONS)
    output = tmp_path / "out.cfs"
    load = np.linspace(-1.0, 1.0, mesh.n_nodes)
    _write(output, mesh, [(1.0, load, np.zeros((mesh.n_nodes, 3)))], mesh_file=supplied)
    with h5py.File(output, "r") as handle:
        assert "wall" in handle["Mesh/Regions"] and "microphone" in handle["Mesh/Groups"]
        assert len(handle["Mesh/Elements/Types"]) == volume.n_cells + 1
        names = handle[f"Results/Mesh/MultiStep_1/ResultDescription/{SOURCE_LOAD}/EntityNames"][()]
        assert sorted(name.decode() for name in names) == sorted(GENERATED_REGIONS)


def test_writer_keeps_an_existing_file(tmp_path):
    mesh = generate_structured_mesh(_mesh_config())
    path = tmp_path / "sources.cfs"
    path.write_text("keep")
    with pytest.raises(FileExistsError):
        _write(path, mesh, [])
    assert path.read_text() == "keep"
