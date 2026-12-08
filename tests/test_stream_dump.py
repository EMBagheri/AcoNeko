"""
Checks the capture of a stream as a source file and its offline replay.
"""

import json
import uuid
from xml.etree import ElementTree

import h5py
import numpy as np

from aconeko.data import SourceGeometry, SourceStep
from aconeko.scripts import stream_hdf5_dump
from aconeko.scripts.permeable_stream_source import (
    DEFAULT_Q0, DEFAULT_RHO0, DEFAULT_SOUND_SPEED,
    analytic_monopole_fields, build_surface_geometry, load_surface_spec, monopole_center,
)
from aconeko.source_readers import StepHandle
from helpers import load_signals, python_module, require_adios2, run_pair, run_solver, solver_config, write_source

PERMEABLE_FIELDS = ("p", "p_dot", "u", "u_dot", "rho", "rho_dot")


class StreamStandIn:
    """
    Stand-in for the ADIOS2 reader with three permeable steps at every second CFD step.
    """

    def __init__(self):
        row = np.arange(5.0)
        self.geometry = SourceGeometry(
            points=np.column_stack((0.1 * row, -0.2 * row, 0.3 * row)), normals=np.tile([0.0, 0.0, 1.0], (5, 1)),
            area=0.25 + 0.01 * row, global_size=5, source_slice=slice(0, 5),
        )
        self.steps = [
            SourceStep(
                step_index=2 * i, write_step=i, time=-0.2 + 0.05 * (i - 1), dt=0.025, p=10.0 * i + row, p_dot=20.0 * i - row,
                source_slice=slice(0, 5), u=np.column_stack((row + i, row, -row)), u_dot=np.ones((5, 3)) * i,
                rho=1.2 + 0.01 * row, rho_dot=0.001 * row,
            )
            for i in (1, 2, 3)
        ]
        self.closed = False

    def open(self):
        pass

    def close(self):
        self.closed = True

    def get_global_source_size(self):
        return 5

    def detect_stream_contract(self):
        return "fwh_permeable"

    def read_static_geometry(self, layout):
        return self.geometry

    def iter_step_handles(self):
        for step in self.steps:
            yield StepHandle(step_index=step.step_index, write_step=step.write_step, time=step.time, dt=step.dt)

    def read_step(self, handle, layout):
        return self.steps[handle.write_step - 1]

    def permeable_density_is_explicit(self):
        return True


def test_a_permeable_stream_is_written_in_the_offline_layout_with_its_xdmf(tmp_path, monkeypatch):
    stand_in = StreamStandIn()
    monkeypatch.setattr(stream_hdf5_dump, "Adios2StreamSourceReader", lambda config, comm: stand_in)
    stream_hdf5_dump.dump_stream(output=tmp_path / "dump.h5", steps=2)

    assert stand_in.closed
    with h5py.File(tmp_path / "dump.h5", "r") as h5:
        assert set(h5) == {"static", "timestep_1", "timestep_2"}
        for name in ("points", "normals", "area"):
            np.testing.assert_array_equal(h5[f"static/{name}"][...], getattr(stand_in.geometry, name))
        for index in (1, 2):
            group, step = h5[f"timestep_{index}"], stand_in.steps[index - 1]
            assert set(group) == set(PERMEABLE_FIELDS)
            assert group.attrs["time"] == step.time and group.attrs["DT"] == stand_in.steps[1].time - stand_in.steps[0].time
            for name in PERMEABLE_FIELDS:
                np.testing.assert_array_equal(group[name][...], getattr(step, name))
    grids = ElementTree.parse(tmp_path / "dump.xmf").getroot().findall("./Domain/Grid/Grid")
    assert [g.attrib["Name"] for g in grids] == ["timestep_1", "timestep_2"]
    assert {a.attrib["Name"] for a in grids[0].findall("./Attribute")} == {"normals", "area", *PERMEABLE_FIELDS}


def test_a_permeable_dump_replays_like_the_same_steps_in_the_offline_layout(tmp_path, monkeypatch):
    stand_in = StreamStandIn()
    monkeypatch.setattr(stream_hdf5_dump, "Adios2StreamSourceReader", lambda config, comm: stand_in)
    stream_hdf5_dump.dump_stream(output=tmp_path / "dump.h5", steps=3, xdmf=False)
    geometry, steps = stand_in.geometry, stand_in.steps
    write_source(
        tmp_path / "direct.h5", geometry.points, geometry.normals, geometry.area, [step.time for step in steps],
        {name: np.array([getattr(step, name) for step in steps]) for name in PERMEABLE_FIELDS}, dt=0.05,
    )
    for name in ("dump", "direct"):
        config = solver_config(tmp_path / f"{name}.h5", tmp_path / f"{name}.npz", receivers=[(0.0, 3.0, 0.0)], model="fwh_permeable")
        config["acoustic_parameters"]["density"] = DEFAULT_RHO0
        run_solver(config, tmp_path, name)
    for replayed, direct in zip(load_signals(tmp_path / "dump.npz"), load_signals(tmp_path / "direct.npz")):
        np.testing.assert_array_equal(replayed, direct)


def dump_command(stream, output, steps):
    return python_module(
        "aconeko.scripts.stream_hdf5_dump", "--stream-name", stream, "--io-name", f"{stream}_io",
        "--output", output, "--steps", steps, "--no-xdmf",
    )


def test_a_curle_stream_is_captured_step_by_step(tmp_path):
    require_adios2()
    times = np.arange(6) * 0.01
    row = np.arange(7.0)
    p = row + 10.0 * np.arange(1, 7)[:, None]
    source = write_source(
        tmp_path / "input.h5", np.column_stack((0.2 * row, np.sin(row), np.cos(row))), [[1.0, 0.0, 0.0]] * 7,
        0.1 + 0.01 * row, times, {"p": p, "p_dot": -p}, dt=0.01,
    )
    stream = f"dump_curle_{uuid.uuid4().hex[:8]}"
    log = run_pair(
        dump_command(stream, tmp_path / "dump.h5", 4),
        python_module("aconeko.scripts.stream_source", source, "--stream-name", stream, "--io-name", f"{stream}_io"),
        tmp_path, stop_producer=True,
    )
    assert "reader closed without waiting for a final marker" in log
    with h5py.File(tmp_path / "dump.h5", "r") as h5, h5py.File(source, "r") as original:
        assert set(h5) == {"static", "timestep_1", "timestep_2", "timestep_3", "timestep_4"}
        for name in ("points", "normals", "area"):
            np.testing.assert_array_equal(h5[f"static/{name}"][...], original[f"static/{name}"][...])
        for step in range(1, 5):
            assert set(h5[f"timestep_{step}"]) == {"p", "p_dot"}
            assert h5[f"timestep_{step}"].attrs["time"] == original[f"timestep_{step}"].attrs["time"]
            np.testing.assert_array_equal(h5[f"timestep_{step}/p"][...], p[step - 1])


SURFACES = {
    "sphere": {"surface_id": 0, "center": [0.0, 0.0, 0.0], "radius": 0.5, "n_points": 32},
    "boxes": [{
        "surface_id": 1, "min_corner": [0.8, -0.2, -0.2], "max_corner": [1.2, 0.2, 0.2], "n_cells": [2, 2, 1],
        "open_faces": ["z_min", "z_max"],
    }],
}
DT, START = 2.5e-5, -5.0e-5


def test_a_permeable_stream_dump_replays_offline_into_one_output_per_surface(tmp_path):
    require_adios2()
    stream = f"dump_permeable_{uuid.uuid4().hex[:8]}"
    producer = python_module(
        "aconeko.scripts.permeable_stream_source", "--surfaces", json.dumps(SURFACES), "--stream-name", stream,
        "--io-name", f"{stream}_io", "--steps", 6, "--dt", DT, f"--start-time={START}",
    )
    run_pair(dump_command(stream, tmp_path / "dump.h5", 4), producer, tmp_path, stop_producer=True)

    geometry = build_surface_geometry(load_surface_spec(SURFACES))
    # Sphere points and the four closed box faces of two cells each
    assert geometry.global_size == 32 + 4 * 2
    with h5py.File(tmp_path / "dump.h5", "r") as h5:
        np.testing.assert_array_equal(h5["static/points"][...], geometry.points)
        for step in range(1, 5):
            fields = analytic_monopole_fields(
                geometry.points, monopole_center(geometry), START + (step - 1) * DT, frequency=100.0,
                q0=DEFAULT_Q0, rho0=DEFAULT_RHO0, sound_speed=DEFAULT_SOUND_SPEED, density_mode="none",
            )
            group = h5[f"timestep_{step}"]
            assert set(group) == {"p", "p_dot", "u", "u_dot"} and np.isclose(group.attrs["DT"], DT, rtol=1.0e-12)
            for name in ("p", "p_dot", "u", "u_dot"):
                np.testing.assert_allclose(group[name][...], getattr(fields, name), rtol=1.0e-12, atol=1.0e-12)

    # Offline replay with one output file per surface
    config = solver_config(tmp_path / "dump.h5", tmp_path / "replay.npz", receivers=[(0.0, 3.0, 0.0)], model="fwh_permeable")
    config["acoustic_parameters"]["density"] = DEFAULT_RHO0
    run_solver(config, tmp_path)
    assert not (tmp_path / "replay.npz").exists()
    for surface in (0, 1):
        time, p_acou, _, _ = load_signals(tmp_path / f"replay_surface_{surface}.npz")
        assert time.size > 0 and np.all(np.isfinite(p_acou)) and np.any(p_acou != 0.0)
