"""
Checks the Curle solver against the analytic solution and two ranks against the serial run.
"""

import numpy as np
import pytest

from helpers import load_signals, mpiexec, python_module, run_command, run_solver, solver_config, write_config, write_source

SOUND_SPEED = 343.0


def curle_reference(times, points, normals, area, observer, p, p_dot):
    """
    Computes the analytic Curle pressure at the receiver as a sum over the source points at their emission times.
    """

    total = np.zeros_like(times)
    for s, point in enumerate(points):
        r_vector = observer - point
        r = np.linalg.norm(r_vector)
        cos_theta = np.dot(r_vector / r, normals[s] / np.linalg.norm(normals[s]))
        emission = times - r / SOUND_SPEED
        total += area[s] * cos_theta / r * (p(s, emission) / r + p_dot(s, emission) / SOUND_SPEED)
    return total / (4.0 * np.pi)


CASES = {
    "one_point": dict(
        n_steps=1001, dt=0.002,
        points=[[0.0, 0.0, 0.0]], normals=[[1.0, 0.0, 0.0]], area=[1.0],
        frequency=[2.0], amplitude=[1.0], phase=[0.0], observer=[2.0, 0.0, 0.0],
    ),
    "three_points": dict(
        n_steps=501, dt=0.004,
        points=[[0.0, 0.0, 0.0], [0.5, 0.2, 0.0], [-0.25, 0.4, 0.1]],
        normals=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], area=[1.0, 0.5, 0.75],
        frequency=[1.0, 1.5, 0.5], amplitude=[1.0, 0.7, 1.2], phase=[0.0, 0.3, -0.4],
        observer=[2.0, 1.0, 0.5],
    ),
}


def make_case(tmp_path, name):
    case = CASES[name]
    omega = 2.0 * np.pi * np.asarray(case["frequency"])
    amplitude = np.asarray(case["amplitude"])
    phase = np.asarray(case["phase"])

    def p(s, t):
        return amplitude[s] * np.sin(omega[s] * t + phase[s])

    def p_dot(s, t):
        return amplitude[s] * omega[s] * np.cos(omega[s] * t + phase[s])

    times = np.arange(case["n_steps"]) * case["dt"]
    n_source = len(case["points"])
    fields = {
        "p": np.column_stack([p(s, times) for s in range(n_source)]),
        "p_dot": np.column_stack([p_dot(s, times) for s in range(n_source)]),
    }
    # Normals of the file point out of the fluid
    normals = -np.asarray(case["normals"], dtype=float)
    source = write_source(tmp_path / "input.h5", case["points"], normals, case["area"], times, fields)
    config = solver_config(source, tmp_path / "output.npz", receivers=[case["observer"]])
    return case, config, p, p_dot


@pytest.mark.parametrize("name", CASES)
def test_curle_matches_the_analytic_solution(tmp_path, name):
    case, config, p, p_dot = make_case(tmp_path, name)
    run_solver(config, tmp_path)
    time, p_acou, p_loading, p_thickness = load_signals(tmp_path / "output.npz")

    reference = curle_reference(
        time, np.asarray(case["points"], float), np.asarray(case["normals"], float),
        np.asarray(case["area"], float), np.asarray(case["observer"], float), p, p_dot,
    )
    assert p_acou.shape == (1, time.size) and time.size > 0.9 * case["n_steps"]
    assert np.max(np.abs(p_acou[0] - reference)) < 5.0e-6
    assert np.linalg.norm(p_acou[0] - reference) < 1.0e-4 * np.linalg.norm(reference)
    np.testing.assert_array_equal(p_loading, p_acou)
    np.testing.assert_array_equal(p_thickness, 0.0)


def test_the_lift_on_a_plate_gives_the_dipole_far_field(tmp_path):
    # Two sides of a small plate with normals into the plate
    normals = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    area = np.array([0.01, 0.01])
    side_pressure = np.array([-1.0, 1.0])
    times = np.arange(2001) * 1.0e-4
    w = 2.0 * np.pi * 50.0
    fields = {"p": np.sin(w * times)[:, None] * side_pressure, "p_dot": w * np.cos(w * times)[:, None] * side_pressure}
    source = write_source(tmp_path / "input.h5", np.zeros((2, 3)), normals, area, times, fields)
    distance = 20.0
    run_solver(solver_config(source, tmp_path / "output.npz", receivers=[(0.0, distance, 0.0)]), tmp_path)
    time, p_acou, _, _ = load_signals(tmp_path / "output.npz")

    # Lift on the plate, minus the force on the fluid
    lift = np.sum(side_pressure * normals[:, 1] * area)
    emission = time - distance / SOUND_SPEED
    far_field = -lift * w * np.cos(w * emission) / (4.0 * np.pi * SOUND_SPEED * distance)
    near_field = -lift * np.sin(w * emission) / (4.0 * np.pi * distance**2)
    assert lift > 0.0 and time.size > 1900
    assert np.max(np.abs(p_acou[0] - far_field - near_field)) < 1.0e-3 * np.max(np.abs(far_field))


def test_two_ranks_give_the_serial_result(tmp_path):
    _, config, _, _ = make_case(tmp_path, "three_points")
    run_solver(config, tmp_path, "serial")
    config["output"]["output_file"] = str(tmp_path / "two_ranks.npz")
    path = write_config(config, tmp_path / "two_ranks.yml")
    run_command(mpiexec(2) + python_module("aconeko.run_aconeko", path), tmp_path)

    serial = load_signals(tmp_path / "output.npz")
    parallel = load_signals(tmp_path / "two_ranks.npz")
    np.testing.assert_array_equal(parallel[0], serial[0])
    for ours, theirs in zip(parallel[1:], serial[1:]):
        np.testing.assert_allclose(ours, theirs, rtol=1.0e-12, atol=1.0e-15)
