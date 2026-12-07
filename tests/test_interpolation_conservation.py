"""
Checks the conservation and the reference loads of the interpolation.
"""

from __future__ import annotations

import numpy as np
import pytest

from aconeko.interpolation.contract import LIGHTHILL, PCWE_NONCONVECTIVE, VolumeSourceContractError
from aconeko.interpolation.engine import InterpolationConfig, Interpolator, ResamplingConfig
from aconeko.interpolation.errors import InterpolationError
from aconeko.interpolation.mesh import HEXA8, validate_acoustic_mesh
from aconeko.interpolation.projection import ProjectionConfig
from aconeko.scripts.mock_volume_source import build_mock_source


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


def _config(resampling=None, quality=1.0e6):
    return InterpolationConfig(
        quadrature_orders=(2,),
        projection=ProjectionConfig(correction_quality_limit=quality),
        source_integral_floor=1.0e-20,
        h_integral_floor=1.0e-20,
        resampling=resampling,
        fade_in_s=0.0,
    )


def _run(kind, steps, *, gradients=False, resampling=None, mesh=None, quality=1.0e6):
    setup, records, end = build_mock_source(
        kind, expected_dynamic_steps=steps, one_point=True, gradients=gradients
    )
    engine = Interpolator(
        setup.attributes, setup.static, mesh or _cell_mesh(), _config(resampling, quality)
    )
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
    with pytest.raises(InterpolationError, match="donor-coverage"):
        _run(PCWE_NONCONVECTIVE, 2, mesh=_cell_mesh(cells=(0, 1, 2)))


def test_correction_above_the_quality_limit_fails_on_every_order():
    with pytest.raises(InterpolationError, match="quadrature-retry-exhausted"):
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
    with pytest.raises(InterpolationError, match="mapping-residual"):
        _run(PCWE_NONCONVECTIVE, 2, mesh=_row_mesh())


def test_records_without_end_are_rejected():
    setup, records, _ = build_mock_source(PCWE_NONCONVECTIVE, expected_dynamic_steps=2, one_point=True)
    engine = Interpolator(setup.attributes, setup.static, _cell_mesh(), _config())
    with pytest.raises(VolumeSourceContractError, match="without the END step"):
        list(engine.run(records))
