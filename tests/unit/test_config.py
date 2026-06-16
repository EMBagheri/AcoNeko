from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from aco_neko.config import ConfigError, ConfigLoader


def write_yaml(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def minimal_config() -> dict:
    return {
        "simulation": {"run_mode": "offline"},
        "source": {
            "mode": "hdf5_batch",
            "hdf5": {"source_file": "source.h5", "start_step": 1, "end_step": None, "stride": 1},
        },
        "acoustic_parameters": {"sound_speed": 343.0},
        "receiver": {"type": "point", "point": {"receiver_coords": [[1.0, 0.0, 0.0]]}},
        "output": {"format": "npz", "output_file": "output.npz"},
    }


def test_config_defaults(tmp_path: Path) -> None:
    cfg = ConfigLoader.load(write_yaml(tmp_path / "case.yml", minimal_config()))
    assert cfg.source.mode == "hdf5_batch"
    assert cfg.source.hdf5.stride == 1
    assert cfg.acoustic_parameters.sound_speed == 343.0
    assert cfg.rotating_frame.enabled is False
    assert cfg.streaming.timestep_batch_size == 2
    assert cfg.parallel.parallel_io is False


def test_rejects_legacy_keys(tmp_path: Path) -> None:
    data = minimal_config()
    data["source"]["hdf5"]["source-file-name"] = "old.h5"
    with pytest.raises(ConfigError, match="legacy"):
        ConfigLoader.load(write_yaml(tmp_path / "case.yml", data))


def test_invalid_cross_section_rule(tmp_path: Path) -> None:
    data = minimal_config()
    data["acoustic_analogy"] = {"model": "fwh"}
    with pytest.raises(ConfigError, match="requires rotating_frame.enabled=true"):
        ConfigLoader.load(write_yaml(tmp_path / "case.yml", data))
