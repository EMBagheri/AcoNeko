"""
Checks that a source streamed over ADIOS2/SST gives the result of the offline run.
"""

import uuid

import numpy as np

from helpers import (
    load_signals, python_module, require_adios2, run_pair, run_solver,
    solver_config, write_config, write_source,
)


def online(config, name):
    """
    Returns the online configuration of an offline one and its new stream name.
    """

    stream = f"{name}_{uuid.uuid4().hex[:8]}"
    online_config = dict(config)
    online_config["simulation"] = {"run_mode": "online"}
    online_config["source"] = {
        "mode": "adios2_stream",
        "adios2": {"io_name": f"{stream}_io", "stream_name": stream, "open_timeout_secs": 30.0},
    }
    return online_config, stream


def compare(online_file, offline_file):
    time_on, p_on, loading_on, thickness_on = load_signals(online_file)
    time_off, p_off, loading_off, thickness_off = load_signals(offline_file)
    np.testing.assert_allclose(time_on, time_off, rtol=0.0, atol=1.0e-12)
    scale = np.max(np.abs(p_off))
    assert scale > 0.0
    for ours, theirs in ((p_on, p_off), (loading_on, loading_off), (thickness_on, thickness_off)):
        np.testing.assert_allclose(ours, theirs, rtol=1.0e-10, atol=1.0e-12 * scale)


def test_curle_stream_gives_the_offline_result(tmp_path):
    require_adios2()
    rng = np.random.default_rng(3)
    times = np.arange(80) * 1.0e-3
    w = 2.0 * np.pi * 60.0
    phase = rng.uniform(0.0, 2.0 * np.pi, 8)
    source = write_source(
        tmp_path / "input.h5", rng.uniform(-0.1, 0.1, (8, 3)), rng.normal(size=(8, 3)),
        rng.uniform(0.5, 1.0, 8), times,
        {"p": np.sin(w * times[:, None] + phase), "p_dot": w * np.cos(w * times[:, None] + phase)},
        dt=1.0e-3,
    )
    config = solver_config(source, tmp_path / "offline.npz", receivers=[(3.0, 0.0, 0.0), (0.0, 2.0, 1.0)])
    run_solver(config, tmp_path, "offline")

    # The source file streamed to a running solver
    online_config, stream = online(config, "curle")
    online_config["output"]["output_file"] = str(tmp_path / "online.npz")
    path = write_config(online_config, tmp_path / "online.yml")
    log = run_pair(
        python_module("aconeko.run_aconeko", path),
        python_module("aconeko.scripts.stream_source", source, "--stream-name", stream, "--io-name", f"{stream}_io"),
        tmp_path,
    )
    assert "received final ADIOS2 stream marker" in log
    compare(tmp_path / "online.npz", tmp_path / "offline.npz")


def test_the_three_sample_formula_keeps_the_phase_of_a_tone():
    # Twenty samples per period
    theta = 2.0 * np.pi / 20.0
    # Backward differences over the exact derivative of a tone
    three_samples = (3.0 - 4.0 * np.exp(-1.0j * theta) + np.exp(-2.0j * theta)) / (2.0j * theta)
    two_samples = (1.0 - np.exp(-1.0j * theta)) / (1.0j * theta)
    assert abs(np.angle(three_samples, deg=True)) < 0.5
    assert abs(np.angle(two_samples, deg=True)) > 8.0
