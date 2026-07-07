import h5py
import numpy as np
import pytest

from aconeko.config import ConfigLoader
from aconeko.mesh import generate_plane_grid_with_topology
from aconeko.receivers import create_receiver_set
from helpers import solver_config, write_config


def receivers_of(tmp_path, receiver, output_format="npz"):
    config = solver_config("input.h5", "output." + output_format)
    config["receiver"] = receiver
    config["output"]["format"] = output_format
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
    receivers = receivers_of(tmp_path, receiver, "hdf5")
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
    receivers = receivers_of(tmp_path, MESH, "hdf5")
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
        receivers_of(tmp_path, MESH, "hdf5")
