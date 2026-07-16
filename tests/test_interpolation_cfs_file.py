"""
Checks the acoustic mesh and the CFS HDF5 file of the nodal loads.
"""

from __future__ import annotations

import numpy as np

from aconeko.interpolation.mesh import (
    GENERATED_REGIONS,
    StructuredMeshConfig,
    generate_structured_mesh,
)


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
