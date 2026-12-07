"""
Checks the FW-H solver in a rotating frame against a lab-frame reference and the reuse of its geometry.
"""

import numpy as np
import pytest

from aconeko import acoustic_analogy
from aconeko.config import ConfigLoader
from aconeko.pipeline import AcousticPipelineFactory
from helpers import load_signals, solver_config, write_config, write_source

SOUND_SPEED = 343.0
DT = 0.0025
PAD = 80
N_STEPS = 801 + 2 * PAD
SIGNAL_FREQUENCY = 0.5

CASES = {
    "loading": dict(area=1.0, pressure=True, thickness=False, observer=[3.0, 1.0, 0.0]),
    "thickness": dict(area=5.0, pressure=False, thickness=True, observer=[3.0, 1.2, 0.0]),
    "loading_and_thickness": dict(area=1.0, pressure=True, thickness=True, observer=[3.0, 1.0, 0.0]),
}


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def lab_frame_reference(times, tau, point, normal, area, p, p_dot, observer, omega, thickness):
    """
    Computes the loading and thickness pressure of one surface point rotating around the z axis.

    The point and its normal are rotated into the lab frame at every source time.
    The time derivative of the loading includes the turning of the normal.
    Both terms are interpolated from their advanced times onto the receiver times.
    """

    omega_vector = np.array([0.0, 0.0, omega])
    loading = np.zeros(tau.size)
    thickness_term = np.zeros(tau.size)
    advanced = np.zeros(tau.size)
    c = SOUND_SPEED
    for j, t in enumerate(tau):
        y = rotation(omega * t) @ point
        n = rotation(omega * t) @ normal
        v = np.cross(omega_vector, y)
        a = np.cross(omega_vector, v)
        r_vector = observer - y
        r = np.linalg.norm(r_vector)
        r_hat = r_vector / r
        m_r, m_dot_r, m_n, m2 = r_hat @ v / c, r_hat @ a / c, v @ n / c, v @ v / c**2
        d1 = 1.0 - m_r
        l_r = p[j] * (r_hat @ n)
        l_r_dot = (p_dot[j] * n + p[j] * np.cross(omega_vector, n)) @ r_hat
        loading[j] = area * (
            l_r_dot / (c * r * d1**2)
            + l_r * m_dot_r / (c * r * d1**3)
            + (l_r - p[j] * m_n) / (r**2 * d1**2)
            + l_r * (m_r - m2) / (r**2 * d1**3)
        )
        if thickness:
            v_n = v @ n
            thickness_term[j] = area * (v_n * m_dot_r / (r * d1**3) + c * v_n * (m_r - m2) / (r**2 * d1**3))
        advanced[j] = t + r / SOUND_SPEED
    scale = 1.0 / (4.0 * np.pi)
    return (
        scale * np.interp(times, advanced, loading, left=0.0, right=0.0),
        scale * np.interp(times, advanced, thickness_term, left=0.0, right=0.0),
    )


def rotating_case(tmp_path, name, omega=20.0):
    case = CASES[name]
    tau = (np.arange(N_STEPS) - PAD) * DT
    amplitude = 1.0 if case["pressure"] else 0.0
    w = 2.0 * np.pi * SIGNAL_FREQUENCY
    p = amplitude * np.sin(w * tau)
    p_dot = amplitude * w * np.cos(w * tau)
    # File normal out of the fluid, reference normal into it
    source = write_source(
        tmp_path / "input.h5", [[1.0, 0.0, 0.0]], [[0.0, -1.0, 0.0]], [case["area"]], tau,
        {"p": p[:, None], "p_dot": p_dot[:, None]}, dt=DT,
    )
    config = solver_config(source, tmp_path / "output.npz", receivers=[case["observer"]], model="fwh")
    # The solver reads the steps between the padding at both ends
    config["source"]["hdf5"].update(start_step=PAD + 1, end_step=N_STEPS - PAD)
    config["rotating_frame"] = {
        "enabled": True, "omega": omega, "rotation_axis": [0.0, 0.0, 1.0],
        "rotation_center": [0.0, 0.0, 0.0], "thickness_noise": case["thickness"],
    }
    return config, tau, p, p_dot


def run(config, path):
    processor = AcousticPipelineFactory(ConfigLoader.load(write_config(config, path))).create_processor()
    processor.run()
    return processor


@pytest.mark.parametrize("name", CASES)
def test_rotating_fwh_matches_the_lab_frame_reference(tmp_path, name):
    config, tau, p, p_dot = rotating_case(tmp_path, name)
    run(config, tmp_path / "case.yml")
    time, p_acou, p_loading, p_thickness = (a.squeeze() for a in load_signals(tmp_path / "output.npz"))

    case = CASES[name]
    loading, thickness = lab_frame_reference(
        time, tau, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), case["area"],
        p, p_dot, np.asarray(case["observer"]), 20.0, case["thickness"],
    )
    np.testing.assert_allclose(p_acou, p_loading + p_thickness, rtol=2.0e-11, atol=2.0e-12)
    for numerical, reference in ((p_loading, loading), (p_thickness, thickness), (p_acou, loading + thickness)):
        assert np.max(np.abs(numerical - reference)) < 5.0e-6
        assert np.linalg.norm(numerical - reference) <= 1.0e-4 * max(np.linalg.norm(reference), 1.0e-30)
    assert np.max(np.abs(p_acou)) > 1.0e-4
    if not case["thickness"]:
        np.testing.assert_array_equal(p_thickness, 0.0)


def test_reuse_over_revolutions_gives_the_direct_result_bit_for_bit(tmp_path, monkeypatch):
    # One revolution in 100 steps, the geometry repeats every revolution
    omega = 2.0 * np.pi / (100 * DT)
    config, _, _, _ = rotating_case(tmp_path, "loading_and_thickness", omega=omega)
    processor = run(config, tmp_path / "cached.yml")
    states = processor.acoustic_analogy._phase_cache._keys.values()
    assert sum(state.hits for state in states) > 0
    cached = load_signals(tmp_path / "output.npz")

    # Direct run, every lookup of the phase cache misses
    monkeypatch.setattr(acoustic_analogy._RotatingPhaseCache, "lookup", lambda self, **_: (None, None))
    config["output"]["output_file"] = str(tmp_path / "direct.npz")
    run(config, tmp_path / "direct.yml")
    for ours, theirs in zip(cached, load_signals(tmp_path / "direct.npz")):
        np.testing.assert_array_equal(ours, theirs)
