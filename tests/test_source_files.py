import h5py
import numpy as np
import pytest

from aconeko.config import ConfigLoader
from aconeko.data import SourceLayout
from aconeko.source_readers import Hdf5BatchSourceReader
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
