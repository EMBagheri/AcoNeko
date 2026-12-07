"""
Checks the point, array, mesh and directivity receivers and the polar table.
"""

import h5py
import numpy as np
import pytest

from aconeko.config import ConfigLoader
from aconeko.directivity import write_directivity_polar_table
from aconeko.mesh import generate_plane_grid_with_topology
from aconeko.receivers import create_receiver_set
from helpers import load_signals, run_solver, solver_config, write_config, write_source


def receivers_of(tmp_path, receiver):
    config = solver_config("input.h5", "output.npz")
    config["receiver"] = receiver
    return create_receiver_set(ConfigLoader.load(write_config(config, tmp_path / "case.yml")).receiver)


def test_point_receivers_keep_their_coordinates(tmp_path):
    coords = [[3.0, 2.0, 30.0], [31.0, 21.0, 3.0]]
    receivers = receivers_of(tmp_path, {"type": "point", "point": {"receiver_coords": coords}})
    np.testing.assert_array_equal(receivers.points, coords)
    assert receivers.topology is None


def test_two_corners_give_a_plane_of_quadrilaterals(tmp_path):
    receiver = {
        "type": "mic_array", "method": "from_corners",
        "from_corners": {"corner_1": [-2.0, -1.0, 0.5], "corner_2": [2.0, 1.0, 0.5], "n_1": 5, "n_2": 3},
    }
    receivers = receivers_of(tmp_path, receiver)
    assert receivers.points.shape == (15, 3)
    np.testing.assert_array_equal(receivers.points[:, 2], 0.5)
    np.testing.assert_array_equal(receivers.points[:5, 0], np.linspace(-2.0, 2.0, 5))
    np.testing.assert_array_equal(receivers.points[::5, 1], [-1.0, 0.0, 1.0])
    assert receivers.topology.shape == (8, 4)
    np.testing.assert_array_equal(receivers.topology[0], [0, 1, 6, 5])

    with pytest.raises(ValueError, match="exactly one unchanged"):
        generate_plane_grid_with_topology([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 3, 2)


def write_mesh(path, topology):
    with h5py.File(path, "w") as h5:
        h5.create_dataset("static/points", data=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        h5.create_dataset("static/topology", data=topology)


MESH = {"type": "mic_array", "method": "from_existing_mesh", "from_existing_mesh": {"existing_mesh": "mesh.h5"}}


def test_a_mesh_file_is_read_next_to_the_configuration(tmp_path, monkeypatch):
    write_mesh(tmp_path / "mesh.h5", np.array([[0, 1, 2]]))
    monkeypatch.chdir(tmp_path.parent)
    receivers = receivers_of(tmp_path, MESH)
    assert receivers.points.shape == (3, 3)
    np.testing.assert_array_equal(receivers.topology, [[0, 1, 2]])


@pytest.mark.parametrize(
    "topology, message",
    [
        (np.array([0, 1, 2]), "must have shape"),
        (np.array([[0.0, 1.0, 2.0]]), "integer point indices"),
        (np.array([[0, 1, 3]]), "indices must be in"),
    ],
)
def test_a_broken_mesh_is_refused(tmp_path, topology, message):
    write_mesh(tmp_path / "mesh.h5", topology)
    with pytest.raises(ValueError, match=message):
        receivers_of(tmp_path, MESH)


@pytest.mark.parametrize(
    "preset, count",
    [
        ({"kind": "arc", "samples": [7], "angular_span_deg": [0.0, 180.0]}, 7),
        ({"kind": "circle", "samples": [12]}, 12),
        ({"kind": "hemisphere", "samples": [4, 8], "polar_axis": [0.0, 0.0, 1.0]}, None),
    ],
)
def test_directivity_presets_lie_on_their_sphere(tmp_path, preset, count):
    center = np.array([1.0, -2.0, 0.5])
    receiver = {"type": "directivity", "directivity": {"center_m": center.tolist(), "radius_m": 3.0, **preset}}
    points = receivers_of(tmp_path, receiver).points
    if count is not None:
        assert points.shape == (count, 3)
    np.testing.assert_allclose(np.linalg.norm(points - center, axis=1), 3.0, rtol=1.0e-12)
    if preset["kind"] == "hemisphere":
        assert np.all(points[:, 2] >= center[2] - 1.0e-12)
    else:
        np.testing.assert_allclose(points[:, 2], center[2], atol=1.0e-12)


def test_an_arc_around_a_dipole_gives_the_cosine_pattern_in_the_polar_table(tmp_path):
    times = np.arange(1001) * 0.002
    w = 2.0 * np.pi * 2.0
    source = write_source(
        tmp_path / "source.h5", [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [1.0], times,
        {"p": np.sin(w * times)[:, None], "p_dot": w * np.cos(w * times)[:, None]},
        attrs={"pressure_reference": 0.0},
    )
    config = solver_config(source, tmp_path / "arc.npz")
    config["receiver"] = {"type": "directivity", "directivity": {
        "kind": "arc", "center_m": [0.0, 0.0, 0.0], "radius_m": 2.0, "plane_normal": [0.0, 0.0, 1.0],
        "reference_direction": [1.0, 0.0, 0.0], "angular_span_deg": [0.0, 180.0], "samples": [7],
        "bands": "octave",
    }}
    run_solver(config, tmp_path)

    with np.load(tmp_path / "arc_polar.npz") as table:
        angles, overall = table["angle_deg"], table["overall_level_db"]
        assert str(table["bands"]) == "octave" and table["level_db"].shape[0] == 7
    assert (tmp_path / "arc_polar.csv").read_text().startswith("# schema ")
    np.testing.assert_allclose(angles, np.linspace(0.0, 180.0, 7))

    # On-axis level from the signal of the first microphone
    on_axis_rms = np.std(load_signals(tmp_path / "arc.npz")[1][0])
    assert overall[0] == pytest.approx(20.0 * np.log10(on_axis_rms / 2.0e-5), abs=0.05)
    # Cosine pattern of a compact dipole along x
    for index in (1, 2, 4, 5):
        assert overall[index] == pytest.approx(overall[0] + 20.0 * np.log10(abs(np.cos(np.deg2rad(angles[index])))), abs=0.05)
    assert overall[3] < overall[0] - 100.0

    # Samples outside time_complete do not count
    with np.load(tmp_path / "arc.npz") as data:
        signals = dict(data)
    times = signals["time_vector"]
    signals["time_complete"] = np.tile([times[100], times[900]], (7, 1))
    tables = []
    for value in (None, 1.0e3):
        if value is not None:
            signals["p_acou"][:, :100] = signals["p_acou"][:, 901:] = value
        np.savez(tmp_path / "arc.npz", **signals)
        _, _, used, total = write_directivity_polar_table(ConfigLoader.load(tmp_path / "case.yml"), tmp_path / "arc.npz")
        with np.load(tmp_path / "arc_polar.npz") as table:
            tables.append(table["level_db"])
    assert (used, total) == (801, times.size)
    np.testing.assert_array_equal(tables[0], tables[1])
