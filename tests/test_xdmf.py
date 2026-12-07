"""
Checks the XDMF files of source files and microphone arrays for ParaView.
"""

from xml.etree import ElementTree

import h5py
import numpy as np
import pytest

from aconeko.scripts.create_xdmf import generate_xdmf, main as create_xdmf
from aconeko.xdmf import XdmfInputOutputCollisionError, XdmfOutputCollisionError
from helpers import run_solver, solver_config, write_source


def source_file(path, permeable=False):
    n = 5
    fields = {"p": np.ones((2, n)), "p_dot": np.zeros((2, n))}
    if permeable:
        fields.update(u=np.ones((2, n, 3)), u_dot=np.zeros((2, n, 3)), rho=np.ones((2, n)), rho_dot=np.zeros((2, n)))
    return write_source(path, np.zeros((n, 3)), [[0.0, 0.0, 1.0]] * n, np.ones(n), [0.0, 0.5], fields)


def attributes(xdmf):
    root = ElementTree.parse(xdmf).getroot()
    grids = root.findall("./Domain/Grid/Grid")
    return grids, {a.attrib["Name"]: a for a in grids[-1].findall("./Attribute")}


def test_a_source_file_becomes_a_time_series_of_point_clouds(tmp_path):
    xdmf = generate_xdmf(source_file(tmp_path / "source.h5"), kind="source")
    assert xdmf == tmp_path / "source.xdmf"
    grids, attrs = attributes(xdmf)
    assert [float(g.find("./Time").attrib["Value"]) for g in grids] == [0.0, 0.5]
    assert grids[0].find("./Topology").attrib == {"TopologyType": "Polyvertex", "NumberOfElements": "5"}
    assert grids[0].find("./Geometry/DataItem").text == "source.h5:/static/points"
    assert set(attrs) == {"normals", "area", "p", "p_dot"}
    assert attrs["p"].find("./DataItem").text == "source.h5:/timestep_2/p"


def test_permeable_fields_keep_their_shapes(tmp_path):
    _, attrs = attributes(generate_xdmf(source_file(tmp_path / "source.h5", permeable=True), kind="source"))
    for name in ("u", "u_dot"):
        assert attrs[name].attrib["AttributeType"] == "Vector"
        assert attrs[name].find("./DataItem").attrib["Dimensions"] == "5 3"
    for name in ("rho", "rho_dot"):
        assert attrs[name].find("./DataItem").attrib["Dimensions"] == "5"


def test_microphone_arrays_get_their_quadrilaterals(tmp_path):
    rng = np.random.default_rng(0)
    times = np.arange(30) * 2.0e-3
    source = write_source(
        tmp_path / "input.h5", rng.uniform(-0.1, 0.1, (3, 3)), rng.normal(size=(3, 3)), np.ones(3), times,
        {"p": np.sin(60.0 * times)[:, None] * np.ones(3), "p_dot": 60.0 * np.cos(60.0 * times)[:, None] * np.ones(3)},
    )
    config = solver_config(source, tmp_path / "mics.h5")
    config["acoustic_parameters"]["sound_speed"] = 10.0
    config["receiver"] = {
        "type": "mic_array", "method": "from_corners",
        "from_corners": {"corner_1": [-1.0, -1.0, 0.5], "corner_2": [1.0, 1.0, 0.5], "n_1": 3, "n_2": 3},
    }
    config["output"]["write_xdmf"] = True
    run_solver(config, tmp_path)

    grids, attrs = attributes(tmp_path / "mics.xdmf")
    with h5py.File(tmp_path / "mics.h5", "r") as h5:
        assert len(grids) == sum(name.startswith("timestep_") for name in h5)
    topology = grids[0].find("./Topology")
    assert topology.attrib == {"Type": "Quadrilateral", "Dimensions": "4"}
    assert "mics.h5:/static/topology" in topology.find("./DataItem").text
    assert attrs["p_acou"].find("./DataItem").text.startswith("mics.h5:/timestep_")


def test_files_are_never_overwritten_by_accident_and_paths_stay_relative(tmp_path, capsys):
    (tmp_path / "data").mkdir()
    source = source_file(tmp_path / "data" / "source.h5")
    before = source.read_bytes()
    with pytest.raises(XdmfInputOutputCollisionError):
        generate_xdmf(source, kind="source", output=source, overwrite=True)
    assert source.read_bytes() == before

    views = tmp_path / "views"
    views.mkdir()
    sidecar = generate_xdmf(source, kind="source", output=views / "source.xdmf")
    assert "../data/source.h5:/static/points" in sidecar.read_text()
    with pytest.raises(XdmfOutputCollisionError):
        generate_xdmf(source, kind="source", output=sidecar)
    assert create_xdmf([str(source), "--kind", "source", "--output", str(sidecar)]) == 2
    assert "XDMF output already exists" in capsys.readouterr().err
    assert create_xdmf([str(source), "--output", str(sidecar), "--overwrite"]) == 0
    assert create_xdmf([str(tmp_path / "missing.h5")]) == 1
    error = capsys.readouterr().err
    assert error.startswith("create_xdmf: error: ") and error.count("\n") == 1
