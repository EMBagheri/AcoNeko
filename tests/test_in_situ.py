"""
Checks that a source streamed over ADIOS2/SST gives the result of the offline run.
"""

import json
import sys
import uuid
from unittest import mock

import h5py
import numpy as np
import pytest

from aconeko.scripts import stream_source
from aconeko.scripts.permeable_stream_source import (
    DEFAULT_DT, DEFAULT_Q0, DEFAULT_RHO0, DEFAULT_SOUND_SPEED,
    analytic_monopole_fields, build_surface_geometry, load_surface_spec, monopole_center,
)
from helpers import (
    load_signals, mpiexec, python_module, require_adios2, require_adios2_mpi, run_pair, run_solver,
    solver_config, write_config, write_source,
)


def online(config, name):
    """
    Returns the online configuration of an offline one and its new stream name.
    """

    stream = f"{name}_{uuid.uuid4().hex[:8]}"
    online_config = dict(config)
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


@pytest.mark.parametrize("reference", [None, 101325.0])
def test_curle_stream_gives_the_offline_result(tmp_path, reference):
    require_adios2()
    rng = np.random.default_rng(3)
    times = np.arange(80) * 1.0e-3
    w = 2.0 * np.pi * 60.0
    phase = rng.uniform(0.0, 2.0 * np.pi, 8)
    source = write_source(
        tmp_path / "input.h5", rng.uniform(-0.1, 0.1, (8, 3)), rng.normal(size=(8, 3)),
        rng.uniform(0.5, 1.0, 8), times,
        {"p": (reference or 0.0) + np.sin(w * times[:, None] + phase), "p_dot": w * np.cos(w * times[:, None] + phase)},
        attrs=None if reference is None else {"pressure_reference": reference}, dt=1.0e-3,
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


def test_a_file_without_dt_streams_the_spacing_of_its_times(tmp_path, monkeypatch):
    source = write_source(
        tmp_path / "input.h5", [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [1.0], [0.0, 0.01, 0.02],
        {"p": np.zeros((3, 1)), "p_dot": np.zeros((3, 1))},
    )
    with h5py.File(source, "a") as h5:
        for step in (1, 2, 3):
            del h5[f"timestep_{step}"].attrs["DT"]

    # Mock ADIOS2 bindings
    adios2 = mock.MagicMock()
    io = adios2.ADIOS.return_value.DeclareIO.return_value
    io.DefineVariable.side_effect = lambda name, *rest: name
    metas = []

    def put(name, values, mode):
        if name == "meta":
            metas.append(np.array(values))

    io.Open.return_value.Put.side_effect = put
    monkeypatch.setattr(stream_source, "adios2", adios2)
    stream_source.main([str(source)])
    # dt of each step and of the end marker
    np.testing.assert_allclose([meta[1] for meta in metas], [0.01, 0.01, 0.01, 0.0], rtol=1.0e-12)


SPHERE = {"sphere": {"surface_id": 0, "center": [0.0, 0.0, 0.0], "radius": 0.25, "n_points": 64}}
STEPS = 120


def permeable_offline(tmp_path, spacing=DEFAULT_DT):
    """
    Writes p, p_dot, u and u_dot of the mock monopole on the sphere to a source file and runs it offline.
    """

    geometry = build_surface_geometry(load_surface_spec(SPHERE))
    times = -0.005 + np.arange(STEPS) * spacing
    fields = [
        analytic_monopole_fields(
            geometry.points, monopole_center(geometry), t, frequency=100.0, q0=DEFAULT_Q0,
            rho0=DEFAULT_RHO0, sound_speed=DEFAULT_SOUND_SPEED, density_mode="none",
        )
        for t in times
    ]
    source = write_source(
        tmp_path / "input.h5", geometry.points, geometry.normals, geometry.area, times,
        {name: np.array([getattr(f, name) for f in fields]) for name in ("p", "p_dot", "u", "u_dot")},
        dt=spacing,
    )
    config = solver_config(source, tmp_path / "offline.npz", receivers=[(2.0, 0.0, 0.0), (0.0, 0.0, 3.0)], model="fwh_permeable")
    config["acoustic_parameters"]["density"] = DEFAULT_RHO0
    run_solver(config, tmp_path, "offline")
    return config


def producer(stream):
    return python_module(
        "aconeko.scripts.permeable_stream_source", "--surfaces", json.dumps(SPHERE),
        "--stream-name", stream, "--io-name", f"{stream}_io", "--steps", STEPS,
    )


# Mock producer with the CFD step as meta dt and samples three steps apart
EVERY_THIRD_STEP = """
import sys
from aconeko.scripts import permeable_stream_source as mock

every_step = mock.dynamic_meta


def every_third_step(*, step, dt, **rest):
    meta = every_step(step=step, dt=dt, **rest).reshape(-1, 4)
    meta[:, 1] = dt / 3.0
    meta[:, 2] = 3.0 * step
    return meta.reshape(-1)


mock.dynamic_meta = every_third_step
sys.exit(mock.main(sys.argv[1:]))
"""


def every_third_step(stream):
    return [
        sys.executable, "-c", EVERY_THIRD_STEP, "--surfaces", json.dumps(SPHERE), "--stream-name", stream,
        "--io-name", f"{stream}_io", "--steps", STEPS, "--dt", 3.0 * DEFAULT_DT,
    ]


def dump(stream, output, steps):
    return python_module(
        "aconeko.scripts.stream_hdf5_dump", "--stream-name", stream, "--io-name", f"{stream}_io",
        "--output", output, "--steps", steps, "--no-write-xdmf",
    )


def test_permeable_stream_gives_the_offline_result(tmp_path):
    require_adios2()
    config = permeable_offline(tmp_path)
    online_config, stream = online(config, "permeable")
    online_config["output"]["output_file"] = str(tmp_path / "online.npz")
    path = write_config(online_config, tmp_path / "online.yml")
    run_pair(python_module("aconeko.run_aconeko", path), producer(stream), tmp_path)
    compare(tmp_path / "online.npz", tmp_path / "offline.npz")


def test_a_permeable_stream_read_with_model_curle_stops(tmp_path):
    require_adios2()
    online_config, stream = online(solver_config(tmp_path / "unused.h5", tmp_path / "online.npz"), "curle_model")
    path = write_config(online_config, tmp_path / "online.yml")
    with pytest.raises(AssertionError, match="holds a permeable source, acoustic_analogy.model needs a wall source"):
        run_pair(python_module("aconeko.run_aconeko", path), producer(stream), tmp_path, stop_producer=True)


# Mock producer with rho 1 under the density policy incompressible_unit
UNIT_DENSITY = """
import sys
import numpy as np
from aconeko.scripts import permeable_stream_source as mock

stream_attributes, dynamic_values = mock._stream_attributes, mock._dynamic_values


def incompressible_unit(surface_set):
    return dict(stream_attributes(surface_set), density_policy="incompressible_unit")


def unit_density(fields):
    values = dynamic_values(fields)
    values.update(rho=np.ones_like(values["p"]), rho_dot=np.zeros_like(values["p"]))
    return values


mock._stream_attributes, mock._dynamic_values = incompressible_unit, unit_density
sys.exit(mock.main(sys.argv[1:]))
"""


def test_an_incompressible_unit_stream_takes_the_density_of_the_configuration(tmp_path):
    require_adios2()
    # Offline result without density data and acoustic_parameters.density of 1.2
    config = permeable_offline(tmp_path)
    online_config, stream = online(config, "unit_density")
    online_config["output"]["output_file"] = str(tmp_path / "online.npz")
    unit = [
        sys.executable, "-c", UNIT_DENSITY, "--surfaces", json.dumps(SPHERE), "--stream-name", stream,
        "--io-name", f"{stream}_io", "--steps", STEPS, "--density-mode", "constant",
    ]
    run_pair(python_module("aconeko.run_aconeko", write_config(online_config, tmp_path / "online.yml")), unit, tmp_path)
    compare(tmp_path / "online.npz", tmp_path / "offline.npz")


def test_two_solver_ranks_read_the_stream_like_one(tmp_path):
    require_adios2_mpi()
    config = permeable_offline(tmp_path)
    online_config, stream = online(config, "two_ranks")
    online_config["output"]["output_file"] = str(tmp_path / "two_ranks.npz")
    path = write_config(online_config, tmp_path / "two_ranks.yml")
    run_pair(mpiexec(2) + python_module("aconeko.run_aconeko", path), producer(stream), tmp_path)
    compare(tmp_path / "two_ranks.npz", tmp_path / "offline.npz")


def test_a_dump_of_a_stream_written_every_second_step_replays_like_in_situ(tmp_path):
    require_adios2()
    times = np.arange(40) * 1.0e-3
    w = 2.0 * np.pi * 60.0
    phase = np.linspace(0.0, 3.0, 8)
    source = write_source(
        tmp_path / "input.h5", np.column_stack((0.1 * phase, np.sin(phase), np.cos(phase))), [[1.0, 0.0, 0.0]] * 8,
        np.full(8, 0.5), times,
        {"p": np.sin(w * times[:, None] + phase), "p_dot": w * np.cos(w * times[:, None] + phase)},
        dt=0.5e-3,
    )
    with h5py.File(source, "a") as h5:
        for index in range(len(times), 0, -1):
            h5.move(f"timestep_{index}", f"timestep_{2 * index}")

    receivers = [(3.0, 0.0, 0.0)]
    online_config, stream = online(solver_config(source, tmp_path / "online.npz", receivers), "every_second")
    run_pair(
        python_module("aconeko.run_aconeko", write_config(online_config, tmp_path / "online.yml")),
        python_module("aconeko.scripts.stream_source", source, "--stream-name", stream, "--io-name", f"{stream}_io"),
        tmp_path,
    )
    stream = f"dump_{stream}"
    run_pair(
        dump(stream, tmp_path / "dump.h5", len(times)),
        python_module("aconeko.scripts.stream_source", source, "--stream-name", stream, "--io-name", f"{stream}_io"),
        tmp_path, stop_producer=True,
    )
    run_solver(solver_config(tmp_path / "dump.h5", tmp_path / "replay.npz", receivers), tmp_path, "replay")
    compare(tmp_path / "replay.npz", tmp_path / "online.npz")


def test_permeable_samples_three_cfd_steps_apart_in_situ_and_from_a_dump(tmp_path):
    require_adios2()
    config = permeable_offline(tmp_path, spacing=3.0 * DEFAULT_DT)
    replay = {
        **config, "source": {"mode": "hdf5_batch", "hdf5": {"source_file": str(tmp_path / "dump.h5")}},
        "output": {**config["output"], "output_file": str(tmp_path / "replay.npz")},
    }
    online_config, stream = online(config, "every_third")
    online_config["output"]["output_file"] = str(tmp_path / "online.npz")
    run_pair(python_module("aconeko.run_aconeko", write_config(online_config, tmp_path / "online.yml")), every_third_step(stream), tmp_path)
    compare(tmp_path / "online.npz", tmp_path / "offline.npz")

    stream = f"dump_{stream}"
    run_pair(dump(stream, tmp_path / "dump.h5", STEPS), every_third_step(stream), tmp_path, stop_producer=True)
    run_solver(replay, tmp_path, "replay")
    compare(tmp_path / "replay.npz", tmp_path / "online.npz")


def test_the_three_sample_formula_keeps_the_phase_of_a_tone():
    # Twenty samples per period
    theta = 2.0 * np.pi / 20.0
    # Backward differences over the exact derivative of a tone
    three_samples = (3.0 - 4.0 * np.exp(-1.0j * theta) + np.exp(-2.0j * theta)) / (2.0j * theta)
    two_samples = (1.0 - np.exp(-1.0j * theta)) / (1.0j * theta)
    assert abs(np.angle(three_samples, deg=True)) < 0.5
    assert abs(np.angle(two_samples, deg=True)) > 8.0
