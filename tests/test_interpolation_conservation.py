"""
Checks the conservation and the reference loads of the interpolation.
"""

from __future__ import annotations

from dataclasses import replace
import subprocess

import h5py
import numpy as np
import pytest
import yaml

from aconeko.interpolation.data import (
    LIGHTHILL,
    PCWE_NONCONVECTIVE,
    REGION_BOX,
    InterpolationConfig,
    ResamplingConfig,
    StructuredMeshConfig,
    VolumeDynamicRecord,
    VolumeEndRecord,
    VolumeRecordHeader,
    VolumeSetupRecord,
    VolumeStaticData,
)
from aconeko.interpolation.engine import Interpolator
from aconeko.interpolation.mesh import HEXA8, donor_to_cell_ownership, generate_structured_mesh, validate_acoustic_mesh
from aconeko.interpolation.projection import canonical_native_moments
from aconeko.interpolation.source_checks import (
    VolumeSourceChecks,
    canonical_nan_array,
    element_crc64,
    mesh_fingerprint,
    window_fingerprint,
)
from aconeko.interpolation.windows import combined_window_value, region_values_at_points, region_window_values
from aconeko.scripts.mock_volume_source import build_mock_source, write_source_file
from helpers import command_env, python_module, require_adios2, require_pysemtools


CELL_CENTRES = ((-4.25, 0.0, 0.0), (-3.75, 0.0, 0.0), (3.75, 0.0, 0.0), (4.25, 0.0, 0.0))
LOW_X_NODES = [0, 3, 4, 7]
HIGH_X_NODES = [1, 2, 5, 6]


def _cell_mesh(cells=range(4)):
    """
    Builds one acoustic hexahedron around each finite-volume cell center.
    """

    coordinates, connectivity = [], []
    for cell in cells:
        low = np.asarray(CELL_CENTRES[cell]) + (-0.24, -0.08, -0.08)
        high = np.asarray(CELL_CENTRES[cell]) + (0.24, 0.08, 0.08)
        start = len(coordinates) + 1
        coordinates.extend(
            (
                (low[0], low[1], low[2]), (high[0], low[1], low[2]),
                (high[0], high[1], low[2]), (low[0], high[1], low[2]),
                (low[0], low[1], high[2]), (high[0], low[1], high[2]),
                (high[0], high[1], high[2]), (low[0], high[1], high[2]),
            )
        )
        connectivity.append(range(start, start + 8))
    count = len(connectivity)
    return validate_acoustic_mesh(
        np.asarray(coordinates),
        np.asarray(connectivity),
        np.full(count, HEXA8),
        [("volume", np.arange(1, count + 1), np.arange(1, 8 * count + 1))],
    )


def _row_mesh():
    """
    Builds a row of hexahedra, the first one without a finite-volume cell center.
    """

    nodes, connectivity = {}, []
    for edges in ((-5.0, -4.5, -4.0, -3.5), (3.5, 4.0, 4.5)):
        for low, high in zip(edges[:-1], edges[1:]):
            corners = [(x, y, z) for z in (-0.25, 0.25) for y, x in ((-0.25, low), (-0.25, high), (0.25, high), (0.25, low))]
            connectivity.append([nodes.setdefault(corner, len(nodes) + 1) for corner in corners])
    count = len(connectivity)
    return validate_acoustic_mesh(
        np.asarray(list(nodes)),
        np.asarray(connectivity),
        np.full(count, HEXA8),
        [("volume", np.arange(1, count + 1), np.arange(1, len(nodes) + 1))],
    )


def _config(kind, quality=1.0e6):
    return InterpolationConfig(
        quadrature_orders=(2,),
        source_integral_floor=1.0e-20,
        h_integral_floor=1.0e-20 if kind == LIGHTHILL else None,
        svd_relative_cutoff=1.0e-12,
        correction_quality_limit=quality,
        correction_reference_floor=1.0e-30,
        moment_floor=1.0e-30,
    )


def _run(kind, steps, *, gradients=False, resampling=None, mesh=None, quality=1.0e6):
    setup, records, end = build_mock_source(
        kind, expected_dynamic_steps=steps, one_point=True, gradients=gradients
    )
    engine = Interpolator(setup.attributes, setup.static, mesh or _cell_mesh(), _config(kind, quality), resampling, 0.0)
    loads = np.stack([step.nodal_load for step in engine.run([*records, end])])
    return setup, records, engine, loads


def _expected(per_cell_values):
    """
    Nodal loads from a low-x and a high-x value per cell and step.
    """

    result = np.zeros((len(per_cell_values), 32))
    for step, cells in enumerate(per_cell_values):
        for cell, (low, high) in enumerate(cells):
            result[step, 8 * cell + np.asarray(LOW_X_NODES)] = low
            result[step, 8 * cell + np.asarray(HIGH_X_NODES)] = high
    return result


REFERENCE = {
    LIGHTHILL: _expected(
        [
            [(-0.00787394, -0.00775106), (0.00775106, 0.00787394),
             (-0.01959269, -0.01946981), (0.01946981, 0.01959269)],
            [(-0.009842425, -0.009688825), (0.009688825, 0.009842425),
             (-0.0244908625, -0.0243372625), (0.0243372625, 0.0244908625)],
            [(-0.01181091, -0.01162659), (0.01162659, 0.01181091),
             (-0.029389035, -0.029204715), (0.029204715, 0.029389035)],
        ]
    ),
    PCWE_NONCONVECTIVE: _expected(
        [
            [(value, value) for value in (0.037841796875, 0.040283203125, 0.0946044921875, 0.1007080078125)],
            [(value, value) for value in (0.052978515625, 0.056396484375, 0.1324462890625, 0.1409912109375)],
            [(value, value) for value in (0.068115234375, 0.072509765625, 0.1702880859375, 0.1812744140625)],
        ]
    ),
}


@pytest.mark.parametrize(
    "kind, steps, gradients, acoustic_dt",
    ((LIGHTHILL, 9, True, 0.03125), (PCWE_NONCONVECTIVE, 13, False, 0.0625)),
)
def test_reference_loads(kind, steps, gradients, acoustic_dt):
    resampling = ResamplingConfig(acoustic_dt, 1.0, 2.0, 2.0, 3.0, 10.0, 4096)
    _, _, engine, loads = _run(kind, steps, gradients=gradients, resampling=resampling)
    assert engine.fir is not None and len(engine.fir.coefficients) == 7
    np.testing.assert_allclose(loads, REFERENCE[kind], rtol=1.0e-12, atol=1.0e-16)


@pytest.mark.parametrize("kind", (LIGHTHILL, PCWE_NONCONVECTIVE))
@pytest.mark.parametrize("gradients", (False, True))
def test_each_cell_keeps_its_native_integral(kind, gradients):
    setup, records, engine, loads = _run(kind, 5, gradients=gradients)
    volumes = setup.static.w_jacobian.reshape(-1)
    assert engine.output_count == len(records)
    for load, record in zip(loads, records):
        native = volumes * record.source.reshape(-1)
        per_cell = load.reshape(4, 8).sum(axis=1)
        np.testing.assert_allclose(per_cell, native, rtol=1.0e-13, atol=1.0e-18)
        if kind == LIGHTHILL:
            assert abs(load.sum()) <= 1.0e-15 * np.abs(load).sum()


def test_gradients_redistribute_the_load_inside_each_cell():
    _, _, _, constant = _run(LIGHTHILL, 3, gradients=False)
    _, _, _, linear = _run(LIGHTHILL, 3, gradients=True)
    np.testing.assert_allclose(
        constant.reshape(3, 4, 8).sum(axis=2), linear.reshape(3, 4, 8).sum(axis=2), rtol=1.0e-13
    )
    assert np.all(np.ptp(constant.reshape(3, 4, 8), axis=2) < 1.0e-15)
    assert np.all(np.ptp(linear.reshape(3, 4, 8), axis=2) > 1.0e-6)


def test_source_cell_outside_the_mesh_is_rejected():
    with pytest.raises(RuntimeError, match="donor-coverage"):
        _run(PCWE_NONCONVECTIVE, 2, mesh=_cell_mesh(cells=(0, 1, 2)))


def test_correction_above_the_quality_limit_fails_on_every_order():
    with pytest.raises(RuntimeError, match="quadrature-retry-exhausted"):
        _run(PCWE_NONCONVECTIVE, 2, gradients=True, quality=1.0e-9)


@pytest.mark.parametrize("kind", (LIGHTHILL, PCWE_NONCONVECTIVE))
def test_samples_of_a_cell_without_a_center_are_removed(kind):
    _, records, _, loads = _run(kind, 4, mesh=_row_mesh())
    assert len(loads) == len(records)
    assert np.max(np.abs(loads[:, LOW_X_NODES])) <= 1.0e-15 * np.max(np.abs(loads))


def test_a_correction_that_misses_its_moment_fails(monkeypatch):
    exact_svd = np.linalg.svd

    def inexact_svd(matrix, **options):
        left, singular, right = exact_svd(matrix, **options)
        return left, 1.001 * singular, right

    monkeypatch.setattr(np.linalg, "svd", inexact_svd)
    with pytest.raises(RuntimeError, match="mapping-residual"):
        _run(PCWE_NONCONVECTIVE, 2, mesh=_row_mesh())


def test_records_without_end_are_rejected():
    setup, records, _ = build_mock_source(PCWE_NONCONVECTIVE, expected_dynamic_steps=2, one_point=True)
    engine = Interpolator(setup.attributes, setup.static, _cell_mesh(), _config(PCWE_NONCONVECTIVE), None, 0.0)
    with pytest.raises(ValueError, match="without the END step"):
        list(engine.run(records))



def _gll(count):
    """
    Nodes and weights of the GLL rule with count points.
    """

    legendre = np.polynomial.legendre
    coefficients = np.zeros(count)
    coefficients[-1] = 1.0
    # Inner nodes from the symmetric Jacobi matrix
    k = np.arange(1.0, count - 2)
    off_diagonal = np.sqrt(k * (k + 2.0) / ((2.0 * k + 1.0) * (2.0 * k + 3.0)))
    inner = np.linalg.eigvalsh(np.diag(off_diagonal, -1)) if count > 2 else []
    nodes = np.concatenate(([-1.0], inner, [1.0]))
    return nodes, 2.0 / (count * (count - 1) * legendre.legval(nodes, coefficients) ** 2)


def _cube_source(kind, regions, fields, *, count=4, order=4, steps=2, half=1.0):
    """
    Builds a source of count^3 box elements on [-half, half]^3 with order GLL points per direction, cells for order 1.
    regions holds box_min, box_max, window_core and window_width of each box region.
    fields returns the source and lighthill_h of a step from the static data.
    """

    nodes, weights = _gll(order) if order > 1 else (np.zeros(1), np.full(1, 2.0))
    reference = np.meshgrid(nodes, nodes, nodes, indexing="ij")[::-1]
    size = 2.0 * half / count
    lower = -half + size * np.arange(count)
    starts = [(x0, y0, z0) for z0 in lower for y0 in lower for x0 in lower]
    x, y, z = (np.stack([start[axis] + 0.5 * size * (reference[axis] + 1.0) for start in starts]) for axis in range(3))
    tensor = weights[:, None, None] * weights[None, :, None] * weights[None, None, :]
    gid = np.arange(1, len(starts) + 1, dtype=np.int64)
    # Elements completely inside each box
    members = [
        gid[np.all([(np.min(a, axis=(1, 2, 3)) >= low) & (np.max(a, axis=(1, 2, 3)) <= high) for a, low, high in zip((x, y, z), box_min, box_max)], axis=0)]
        for box_min, box_max, _, _ in regions
    ]
    static = VolumeStaticData(
        element_gid=gid,
        point_gid=np.arange(x.size, dtype=np.int64).reshape(x.shape),
        x=x,
        y=y,
        z=z,
        w_jacobian=np.ascontiguousarray(np.broadcast_to(tensor * (0.5 * size) ** 3, x.shape)),
        window_value=np.zeros_like(x),
        region_type=np.full(len(regions), REGION_BOX, dtype=np.int32),
        region_id=np.arange(1, len(regions) + 1, dtype=np.int32),
        box_min=np.asarray([item[0] for item in regions], dtype=np.float64),
        box_max=np.asarray([item[1] for item in regions], dtype=np.float64),
        sphere_center=canonical_nan_array((len(regions), 3)),
        sphere_radius=canonical_nan_array((len(regions),)),
        window_core=np.asarray([item[2] for item in regions], dtype=np.float64),
        window_width=np.asarray([item[3] for item in regions], dtype=np.float64),
        region_element_offsets=np.concatenate(([0], np.cumsum([len(item) for item in members]))).astype(np.int64),
        region_element_gid=np.concatenate(members),
        derivative_stencil_layers=np.zeros(3, dtype=np.int32),
    )
    static = replace(static, window_value=combined_window_value(region_window_values(static)))
    setup, _, _ = build_mock_source(kind, expected_dynamic_steps=steps, one_point=order == 1)
    attributes = replace(
        setup.attributes,
        window_fingerprint=window_fingerprint(static),
        mesh_fingerprint=mesh_fingerprint(static, order, order, order),
        nel_global=len(starts),
        lx=order,
        ly=order,
        lz=order,
        nq_global=x.size,
        region_count=len(regions),
    )
    records = []
    for step in range(steps):
        source, h = fields(static, step)
        integral = np.sum((static.w_jacobian * source).reshape(len(starts), -1), axis=1)
        h_integral = None if h is None else np.sum((static.w_jacobian[..., None] * h).reshape(len(starts), -1, 3), axis=1)
        present = {"step_int", "step_real", "source", "element_integral_source", "element_crc64"}
        if h is not None:
            present.update(("lighthill_h", "element_integral_h"))
        records.append(
            VolumeDynamicRecord(
                header=VolumeRecordHeader(1, step, step, attributes.time_origin + step * attributes.source_dt, attributes.source_dt),
                source=source,
                lighthill_h=h,
                element_integral_source=integral,
                element_integral_h=h_integral,
                element_crc64=element_crc64(kind, source, integral, lighthill_h=h, element_integral_h=h_integral),
                present_variables=frozenset(present),
            )
        )
    end = VolumeEndRecord(
        header=VolumeRecordHeader(2, steps, -1, attributes.time_origin + steps * attributes.source_dt, attributes.source_dt)
    )
    return attributes, static, records, end


CUBE_REGION = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))


def _smooth(static, step):
    return (1.0 + step) * (1.0 + 0.3 * static.x + 0.2 * static.y**2) * static.window_value, None


def _aligned_mesh(spacing):
    """
    Structured mesh with cell faces on the element faces of _cube_source.
    """

    return generate_structured_mesh(
        StructuredMeshConfig(
            source_min=(-1.0, -1.0, -1.0), source_max=(1.0, 1.0, 1.0), margins=(1.0,) * 6, pml=(1.0,) * 6,
            f_max=10.0, c_min=343.0, points_per_wavelength=10.0, core_spacing=(spacing,) * 3, grading_cap=1.25,
            grading_growth=1.25,
        )
    )


def _exact_loads(mesh, static, gauss=8):
    """
    Galerkin loads of the first step of _smooth on the HEXA8 cells, gauss Gauss points per direction.
    """

    points, weights = np.polynomial.legendre.leggauss(gauss)
    corners = mesh.coordinates[mesh.connectivity - 1]
    low, high = corners.min(axis=1), corners.max(axis=1)
    loads = np.zeros(mesh.n_nodes)
    for cell in np.flatnonzero(np.all(high > -1.0, axis=1) & np.all(low < 1.0, axis=1)):
        axes = [0.5 * (low[cell, a] + high[cell, a]) + 0.5 * (high[cell, a] - low[cell, a]) * points for a in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        window = combined_window_value(region_values_at_points(static, grid))
        weighted = (1.0 + 0.3 * grid[:, 0] + 0.2 * grid[:, 1] ** 2) * window * np.prod(0.5 * (high[cell] - low[cell]))
        weighted *= np.einsum("i,j,k->ijk", weights, weights, weights).reshape(-1)
        for node in mesh.connectivity[cell] - 1:
            shape = np.prod(1.0 - np.abs(grid - mesh.coordinates[node]) / (high[cell] - low[cell]), axis=1)
            loads[node] += np.sum(shape * weighted)
    return loads



def _ownership(mesh, static):
    points = np.column_stack((static.x.reshape(-1), static.y.reshape(-1), static.z.reshape(-1)))
    centres = np.column_stack([np.mean(a.reshape(len(a), -1), axis=1) for a in (static.x, static.y, static.z)])
    return donor_to_cell_ownership(mesh, points, static.point_gid.reshape(-1), np.repeat(centres, static.x[0].size, axis=0))


def _interpolate(directory, source, spacing, orders=None):
    """
    Writes the source to a BP file and runs aconeko-interpolate on the mesh of _aligned_mesh.
    Returns the result of the command and the acouRhsLoad of the first step on all nodes.
    """

    attributes, static, records, end = source
    write_source_file(directory / "source.bp", VolumeSetupRecord(attributes, static), tuple(records), end)
    case = {
        "source": "source.bp",
        "output": "sources.cfs",
        "acoustic_mesh": {
            "structured": {
                "source_min_m": [-1.0, -1.0, -1.0], "source_max_m": [1.0, 1.0, 1.0],
                "margins_m": [1.0] * 6, "pml_thickness_m": [1.0] * 6, "core_spacing_m": [spacing] * 3,
                "highest_frequency_hz": 10.0, "minimum_sound_speed_m_s": 343.0,
                "points_per_wavelength": 10.0, "grading_cap": 1.25,
            }
        },
    }
    if orders is not None:
        case["interpolation"] = {"quadrature_orders": list(orders)}
    (directory / "case.yml").write_text(yaml.safe_dump(case))
    result = subprocess.run(
        python_module("aconeko.interpolation.cli", directory / "case.yml", "--overwrite"),
        cwd=directory, env=command_env(), capture_output=True, text=True, timeout=180,
    )
    if result.returncode != 0:
        return result, None
    with h5py.File(directory / "sources.cfs", "r") as handle:
        load = np.zeros(handle["Mesh/Nodes/Coordinates"].shape[0])
        nodes = handle["Mesh/Regions/source_support/Nodes"][()].astype(np.int64) - 1
        load[nodes] = handle["Results/Mesh/MultiStep_1/Step_1/acouRhsLoad/source_support/Nodes/Real"][()][:, 0]
    return result, load


def test_aligned_cells_keep_the_integrals_of_their_elements(tmp_path):
    require_adios2()
    require_pysemtools()
    source = _cube_source(PCWE_NONCONVECTIVE, (CUBE_REGION,), _smooth)
    _, static, records, _ = source
    element_integral = records[0].element_integral_source
    centres = np.column_stack([np.mean(a, axis=(1, 2, 3)) for a in (static.x, static.y, static.z)])
    errors = []
    for spacing in (1.0, 0.5):
        mesh = _aligned_mesh(spacing)
        kept = canonical_native_moments(
            _ownership(mesh, static), static.point_gid.reshape(-1), static.w_jacobian.reshape(-1),
            records[0].source.reshape(-1), np.ones((1, static.x.size)), mesh.n_cells,
        )[:, 0]
        # Element integrals added to the cell of each element center
        corners = mesh.coordinates[mesh.connectivity - 1]
        inside = np.all((centres[:, None] > corners.min(axis=1)) & (centres[:, None] < corners.max(axis=1)), axis=2)
        expected = np.bincount(np.argmax(inside, axis=1), weights=element_integral, minlength=mesh.n_cells)
        np.testing.assert_allclose(kept, expected, rtol=0, atol=1.0e-14 * np.max(np.abs(expected)))
        # Nodal loads with the default quadrature orders
        result, load = _interpolate(tmp_path, source, spacing)
        assert result.returncode == 0, result.stderr
        assert abs(np.sum(load) - np.sum(element_integral)) <= 1.0e-14 * np.sum(np.abs(element_integral))
        exact = _exact_loads(mesh, static)
        errors.append(np.linalg.norm(load - exact) / np.linalg.norm(exact))
    assert errors[1] < 0.25 * errors[0]


def test_finite_volume_centres_on_cell_faces_are_shared_equally():
    setup, _, _ = build_mock_source(PCWE_NONCONVECTIVE, expected_dynamic_steps=1, one_point=True)
    static = setup.static
    # Eight cells around the first center (-4.25, 0, 0) and one cell around each other center
    nodes, connectivity = {}, []
    boxes = [((low_x, low_y, low_z), (low_x + 0.25, low_y + 0.25, low_z + 0.25)) for low_z in (-0.25, 0.0) for low_y in (-0.25, 0.0) for low_x in (-4.5, -4.25)]
    boxes += [((x - 0.125, -0.25, -0.25), (x + 0.125, 0.25, 0.25)) for x in (-3.75, 3.75, 4.25)]
    for low, high in boxes:
        corners = [(x, y, z) for z in (low[2], high[2]) for x, y in ((low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1]))]
        connectivity.append([nodes.setdefault(corner, len(nodes) + 1) for corner in corners])
    mesh = validate_acoustic_mesh(
        np.asarray(list(nodes)), np.asarray(connectivity), np.full(len(connectivity), HEXA8),
        [("volume", np.arange(1, len(connectivity) + 1), np.arange(1, len(nodes) + 1))],
    )
    donor, cell, share = _ownership(mesh, static)
    weight = static.w_jacobian.reshape(-1)
    kept = canonical_native_moments(
        (donor, cell, share), static.point_gid.reshape(-1), weight, np.ones(len(weight)),
        np.ones((1, len(weight))), mesh.n_cells,
    )[:, 0]
    assert sorted(cell[donor == 0]) == list(range(8)) and np.all(share[donor == 0] == 0.125)
    np.testing.assert_array_equal(kept[:8], 0.125 * weight[0])
    np.testing.assert_array_equal(kept[8:], weight[1:])


def test_points_on_element_faces_take_one_value(tmp_path):
    require_adios2()
    require_pysemtools()
    source = _cube_source(PCWE_NONCONVECTIVE, (CUBE_REGION,), _smooth)
    result, load = _interpolate(tmp_path, source, 1.0, orders=(3,))
    assert result.returncode == 0, result.stderr
    total = np.sum(source[2][0].element_integral_source)
    assert abs(np.sum(load) - total) <= 1.0e-14 * np.sum(np.abs(load))

    def jump(static, step):
        values, _ = _smooth(static, step)
        return values * np.where(static.element_gid == 22, 2.0, 1.0)[:, None, None, None], None

    result, _ = _interpolate(tmp_path, _cube_source(PCWE_NONCONVECTIVE, (CUBE_REGION,), jump), 1.0, orders=(3,))
    assert result.returncode == 1 and "[sampling-discontinuous]" in result.stderr


def _laplacian(static, step):
    """
    Seven-point Laplacian of a bump on 8 x 8 x 8 cells of width 0.125, its sum over the cells is zero.
    """

    x, y, z = (axis.reshape(8, 8, 8) for axis in (static.x, static.y, static.z))
    radius = (x**2 + y**2 + z**2) / 0.38**2
    bump = np.pad(np.where(radius < 1.0, (1.0 - radius) ** 3, 0.0) * (1.0 + 0.3 * x + 0.2 * y**2) * (1.0 + 0.5 * step), 1)
    laplacian = sum(np.roll(bump, shift, axis) for axis in range(3) for shift in (1, -1)) - 6.0 * bump
    return np.ascontiguousarray(laplacian[1:-1, 1:-1, 1:-1].reshape(-1, 1, 1, 1)) / 0.125**2, None


def test_cancelling_loads_pass_the_conservation_check_of_the_file(tmp_path):
    require_adios2()
    region = ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), (0.25, 0.25, 0.25))
    source = _cube_source(PCWE_NONCONVECTIVE, (region,), _laplacian, count=8, order=1, steps=4, half=0.5)
    result, load = _interpolate(tmp_path, source, 1.0, orders=(3,))
    assert result.returncode == 0, result.stderr
    # The nodal loads cancel to a small part of the source terms
    _, static, records, _ = source
    assert np.sum(np.abs(load)) < 0.01 * np.sum(np.abs(static.w_jacobian * records[0].source))


def test_lighthill_source_with_overlapping_regions_is_accepted():
    overlapping = ((0.0, -1.0, -1.0), (1.0, 1.0, 1.0), (0.25, 0.5, 0.5), (0.25, 0.5, 0.5))

    def lighthill(static, step):
        weights = static.w_jacobian * static.window_value
        shift = np.sum(weights * static.x) / np.sum(weights)
        h = static.window_value[..., None] * np.stack((static.x - shift, static.y, static.z), axis=-1)
        return (1.0 + step) * (static.x - shift) * static.window_value, (1.0 + step) * h

    attributes, static, records, end = _cube_source(LIGHTHILL, (CUBE_REGION, overlapping), lighthill)
    checks = VolumeSourceChecks(lighthill_source_integral_floor=1.0e-20, lighthill_h_integral_floor=1.0e-20)
    checks.validate_setup(attributes, static)
    for record in records:
        checks.validate_dynamic(record)
    checks.validate_end(end.header, end.present_variables)
    checks.finish()
