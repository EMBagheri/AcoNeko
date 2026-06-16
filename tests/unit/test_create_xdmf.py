from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

from aco_neko.scripts.create_xdmf import generate_xdmf


def test_source_xdmf_uses_polyvertex(tmp_path: Path) -> None:
    h5_file = tmp_path / "source.h5"
    with h5py.File(h5_file, "w") as h5:
        static = h5.create_group("static")
        static.create_dataset("points", data=np.zeros((3, 3)))
        static.create_dataset("normals", data=np.zeros((3, 3)))
        static.create_dataset("area", data=np.ones(3))
        group = h5.create_group("timestep_1")
        group.attrs["time"] = 0.0
        group.create_dataset("p", data=np.ones(3))
        group.create_dataset("p_dot", data=np.ones(3))
    xdmf = generate_xdmf(h5_file, kind="source")
    text = xdmf.read_text()
    assert "Polyvertex" in text
    assert "/static/points" in text
    assert "/timestep_1/p" in text


def test_mic_array_xdmf_uses_topology(tmp_path: Path) -> None:
    h5_file = tmp_path / "mic.h5"
    with h5py.File(h5_file, "w") as h5:
        static = h5.create_group("static")
        static.create_dataset("points", data=np.zeros((4, 3)))
        static.create_dataset("topology", data=np.array([[0, 1, 2, 3]], dtype=np.int64))
        group = h5.create_group("timestep_1")
        group.attrs["time"] = 0.0
        group.create_dataset("p_acou", data=np.ones(4))
    xdmf = generate_xdmf(h5_file, kind="mic_array")
    text = xdmf.read_text()
    assert "Quadrilateral" in text
    assert "/static/topology" in text
    assert "/timestep_1/p_acou" in text
