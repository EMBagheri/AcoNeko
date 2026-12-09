"""
Checks the reading of Curle and permeable HDF5 source files and ADIOS2 streams and the data they refuse.
"""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from aconeko.config import ConfigLoader
from aconeko.data import SourceLayout
from aconeko import source_readers
from aconeko.source_readers import Adios2StreamSourceReader, Hdf5BatchSourceReader, StepHandle
from helpers import load_signals, run_solver, solver_config, write_config, write_source

POINTS = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
NORMALS = [[0.0, 0.0, 1.0]] * 4
AREA = [1.0, 2.0, 3.0, 4.0]


def curle_file(path, n_steps=10, times=None):
    times = np.arange(n_steps) * 0.1 if times is None else np.asarray(times)
    p = np.arange(len(times))[:, None] + 10.0 * np.arange(4)
    return write_source(path, POINTS, NORMALS, AREA, times, {"p": p, "p_dot": -p})


def read_all(tmp_path, config):
    reader = Hdf5BatchSourceReader(ConfigLoader.load(write_config(config, tmp_path / "read.yml")))
    reader.open()
    try:
        size = reader.get_global_source_size()
        layout = SourceLayout(size, 0, size)
        geometry = reader.read_static_geometry(layout)
        steps = [reader.read_step(handle, layout) for handle in reader.iter_step_handles()]
    finally:
        reader.close()
    return geometry, steps


def test_steps_are_selected_and_the_source_region_is_applied(tmp_path):
    source = curle_file(tmp_path / "input.h5")
    config = solver_config(source, tmp_path / "out.npz")
    config["source"]["hdf5"].update(start_step=2, end_step=8, stride=2)
    config["source_region"] = {"min_corner": [0.5, -1.0, -1.0], "max_corner": [2.5, 1.0, 1.0]}
    geometry, steps = read_all(tmp_path, config)

    np.testing.assert_array_equal(geometry.points[:, 0], [1.0, 2.0])
    np.testing.assert_array_equal(geometry.area, [2.0, 3.0])
    assert [step.step_index for step in steps] == [2, 4, 6, 8]
    np.testing.assert_allclose([step.time for step in steps], [0.1, 0.3, 0.5, 0.7])
    np.testing.assert_array_equal(steps[1].p, [13.0, 23.0])
    np.testing.assert_array_equal(steps[1].p_dot, [-13.0, -23.0])
    assert steps[0].u is None


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda h5: h5["timestep_3"].pop("p_dot"), "/timestep_3/p_dot"),
        (lambda h5: h5["timestep_4/p"].__setitem__(0, np.nan), "non-finite"),
        (lambda h5: h5["timestep_2"].attrs.__delitem__("time"), "/timestep_2@time"),
    ],
)
def test_a_damaged_file_is_refused_with_the_place_named(tmp_path, damage, message):
    source = curle_file(tmp_path / "input.h5")
    with h5py.File(source, "r+") as h5:
        damage(h5)
    config = solver_config(source, tmp_path / "out.npz")
    with pytest.raises((KeyError, ValueError), match=message):
        read_all(tmp_path, config)


def stream_reader(tmp_path):
    config = solver_config(tmp_path / "unused.h5", tmp_path / "out.npz")
    config["source"] = {"mode": "adios2_stream", "adios2": {"io_name": "io", "stream_name": "stream"}}
    return Adios2StreamSourceReader(ConfigLoader.load(write_config(config, tmp_path / "stream.yml")))


def test_a_stream_that_cannot_open_stops_with_a_clear_message(tmp_path, monkeypatch):
    class Io:
        def SetEngine(self, name):
            pass

        def SetParameter(self, key, value):
            pass

        def Open(self, *arguments):
            raise ValueError("no writer")

    # ADIOS2 bindings without MPI and without a writer on the stream
    bindings = SimpleNamespace(ADIOS=lambda *comm: SimpleNamespace(DeclareIO=lambda name: Io()), Mode=SimpleNamespace(Read=0))
    monkeypatch.setattr(source_readers, "adios2", bindings)
    reader = stream_reader(tmp_path)
    reader.comm = SimpleNamespace(Get_size=lambda: 2)
    with pytest.raises(RuntimeError, match="multi-rank launch requires ADIOS2 Python bindings built with MPI"):
        reader.open()
    reader.comm = None
    with pytest.raises(RuntimeError, match=r"did not open within 5 s \(source.adios2.open_timeout_secs\): no writer"):
        reader.open()


def test_a_stream_step_with_non_finite_pressure_is_refused(tmp_path, monkeypatch):
    reader = stream_reader(tmp_path)
    handle = StepHandle(step_index=3, write_step=3, time=0.0, dt=1.0)
    # A step of the stream with NaN in p_dot
    reader._active_handle = handle
    monkeypatch.setattr(reader, "_read_1d", lambda name, source_slice: np.array([1.0, np.nan if name == "p_dot" else 2.0]))
    with pytest.raises(ValueError, match="ADIOS2 dynamic step 3: p_dot contains non-finite values"):
        reader.read_step(handle, SourceLayout(2, 0, 2))


def test_uneven_steps_need_time_interpolation(tmp_path):
    source = curle_file(tmp_path / "input.h5", times=[0.0, 0.1, 0.25, 0.3, 0.4])
    config = solver_config(source, tmp_path / "out.npz")
    with pytest.raises(ValueError, match="time_interpolation"):
        read_all(tmp_path, config)


def test_a_declared_pressure_reference_is_removed(tmp_path, capsys):
    times = np.arange(200) * 2.0e-3
    p = np.sin(2.0 * np.pi * 5.0 * times)[:, None] * [1.0, 0.5, -0.5, 1.0]
    fields = {"p": p, "p_dot": 2.0 * np.pi * 5.0 * np.cos(2.0 * np.pi * 5.0 * times)[:, None] * [1.0, 0.5, -0.5, 1.0]}
    clean = write_source(tmp_path / "clean.h5", POINTS, NORMALS, AREA, times, fields)
    offset = dict(fields, p=p + 101325.0)
    gauge = write_source(tmp_path / "gauge.h5", POINTS, NORMALS, AREA, times, offset, attrs={"pressure_reference": 101325.0})

    receivers = [(1.0, 2.0, 3.0)]
    run_solver(solver_config(clean, tmp_path / "clean.npz", receivers), tmp_path, "clean")
    assert "declares no 'pressure_reference'" in capsys.readouterr().err
    run_solver(solver_config(gauge, tmp_path / "gauge.npz", receivers), tmp_path, "gauge")
    assert "pressure_reference" not in capsys.readouterr().err
    np.testing.assert_allclose(
        load_signals(tmp_path / "gauge.npz")[1], load_signals(tmp_path / "clean.npz")[1], rtol=0.0, atol=1.0e-9,
    )


def permeable_file(path, with_density=True, drop=None, dtype=np.float64):
    times = np.arange(6) * 0.01
    n = len(POINTS)
    fields = {
        "p": np.ones((6, n)), "p_dot": np.zeros((6, n)),
        "u": np.full((6, n, 3), 0.1), "u_dot": np.zeros((6, n, 3)),
    }
    if with_density:
        fields.update(rho=np.full((6, n), 1.3), rho_dot=np.zeros((6, n)))
    source = write_source(path, POINTS, NORMALS, AREA, times, fields, dt=0.01)
    with h5py.File(source, "r+") as h5:
        if drop:
            del h5[drop]
        data = h5["timestep_1/p"][...]
        del h5["timestep_1/p"]
        h5["timestep_1"].create_dataset("p", data=data.astype(dtype))
    return source


def read_permeable(tmp_path, source):
    config = solver_config(source, tmp_path / "out.npz", model="fwh_permeable")
    config["acoustic_parameters"]["density"] = 1.2
    return read_all(tmp_path, config)


def test_permeable_files_carry_velocity_and_an_optional_density_pair(tmp_path):
    _, steps = read_permeable(tmp_path, permeable_file(tmp_path / "with.h5", dtype=np.float32))
    assert steps[0].p.dtype == np.float64
    np.testing.assert_array_equal(steps[0].u, 0.1)
    np.testing.assert_array_equal(steps[0].rho, 1.3)

    # Without density data the analogy takes acoustic_parameters.density
    _, steps = read_permeable(tmp_path, permeable_file(tmp_path / "without.h5", with_density=False))
    assert steps[0].rho is None and steps[0].rho_dot is None


@pytest.mark.parametrize(
    "drop, message",
    [("timestep_2/u_dot", "u_dot"), ("timestep_1/rho_dot", "rho_dot")],
)
def test_incomplete_permeable_files_are_refused(tmp_path, drop, message):
    with pytest.raises((KeyError, ValueError), match=message):
        read_permeable(tmp_path, permeable_file(tmp_path / "input.h5", drop=drop))


def test_permeable_files_need_the_step_size(tmp_path):
    source = permeable_file(tmp_path / "input.h5")
    with h5py.File(source, "r+") as h5:
        del h5["timestep_3"].attrs["DT"]
    with pytest.raises((KeyError, ValueError), match="DT"):
        read_permeable(tmp_path, source)


def test_a_file_of_the_other_kind_of_source_stops_the_run(tmp_path):
    for model, source, kinds in (
        ("curle", permeable_file(tmp_path / "permeable.h5"), "permeable source, acoustic_analogy.model needs a wall"),
        ("fwh_permeable", curle_file(tmp_path / "curle.h5"), "wall source, acoustic_analogy.model needs a permeable"),
    ):
        with pytest.raises(ValueError, match=f"holds a {kinds} source"):
            run_solver(solver_config(source, tmp_path / "out.npz", model=model), tmp_path, model)
