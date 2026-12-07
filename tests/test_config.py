"""
Checks the defaults, the receiver types and the refused input of the YAML configuration.
"""

import copy

import pytest

from aconeko.config import ConfigError, ConfigLoader
from aconeko.run_aconeko import main as run_aconeko
from helpers import solver_config, write_config

BASE = solver_config("input.h5", "output.npz")

RECEIVERS = {
    "point": ({"type": "point", "point": {"receiver_coords": [[1.0, 0.0, 0.0]]}}, "npz"),
    "corners": ({
        "type": "mic_array", "method": "from_corners",
        "from_corners": {"corner_1": [-1.0, -1.0, 1.0], "corner_2": [1.0, 1.0, 1.0], "n_1": 4, "n_2": 3},
    }, "hdf5"),
    "mesh": ({
        "type": "mic_array", "method": "from_existing_mesh",
        "from_existing_mesh": {"existing_mesh": "receivers.h5"},
    }, "hdf5"),
    "directivity": ({"type": "directivity", "directivity": {
        "kind": "hemisphere", "center_m": [0.0, 0.0, 0.0], "radius_m": 5.0,
        "polar_axis": [0.0, 0.0, 1.0], "samples": [4, 8], "bands": "octave",
    }}, "npz"),
}


def config_with(**changes):
    config = copy.deepcopy(BASE)
    for dotted, value in changes.items():
        *parents, key = dotted.split("__")
        section = config
        for name in parents:
            section = section.setdefault(name, {})
        section[key] = value
    return config


def load(tmp_path, config):
    return ConfigLoader.load(write_config(config, tmp_path / "case.yml"))


def test_a_minimal_file_gets_the_defaults(tmp_path):
    config = load(tmp_path, BASE)
    assert config.acoustic_analogy.model == "curle"
    assert config.source.hdf5.start_step == 1 and config.source.hdf5.end_step is None
    assert config.streaming.timestep_batch_size == 2
    assert config.parallel.decomposition == "source" and not config.parallel.parallel_io
    assert config.acoustic_parameters.density == 1.0 and config.acoustic_parameters.length_scale == 1.0
    assert config.output.update.flush_interval_steps == 1


@pytest.mark.parametrize("name", RECEIVERS)
def test_every_receiver_type_loads(tmp_path, name):
    receiver, output_format = RECEIVERS[name]
    config = load(tmp_path, config_with(receiver=receiver))
    assert config.receiver.type == receiver["type"] and config.output_format == output_format
    if name == "mesh":
        assert config.receiver.from_existing_mesh.existing_mesh == (tmp_path / "receivers.h5").resolve()
    if name == "directivity":
        assert config.receiver.directivity.samples == (4, 8)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"output__update__flush_intervall_steps": 2}, "output.update.*flush_intervall_steps"),
        ({"source__adios2": {"stram_name": "S"}}, "source.adios2.*stram_name"),
        ({"receiver__from_corners": {"typo": 1}}, "receiver.from_corners.*typo"),
        ({"ouput": {"output_file": "out.npz"}}, "ouput"),
    ],
    ids=["nested", "inactive_source", "inactive_receiver", "top_level"],
)
def test_unknown_keys_are_refused_with_their_path(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, config_with(**changes))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"acoustic_analogy__model": "curl"}, "acoustic_analogy.model"),
        ({"acoustic_parameters__sound_speed": 0.0}, "sound_speed must be positive"),
        ({"parallel__parallel_io": True}, "parallel_io=true requires receiver.type='mic_array'"),
        ({"parallel__decomposition": "receiver"}, "decomposition='receiver' requires receiver.type='mic_array'"),
        ({"source__hdf5__time_interpolation": {"enabled": "false"}}, "must be a boolean"),
        ({"source__hdf5__stride": 0}, "stride must be >= 1"),
        ({"source__hdf5__filter": {"enabled": True}}, "cutoff_frequency is required"),
        ({"streaming__timestep_batch_size": 1}, "timestep_batch_size must be >= 2"),
        ({"rotating_frame__omega": 100.0}, "used by model fwh only, not by model 'curle'"),
    ],
)
def test_wrong_values_are_refused(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, config_with(**changes))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"simulation": {"run_mode": "offline"}}, "Unknown top-level.*simulation"),
        ({"rotating_frame__enabled": False}, "Unknown configuration key.*rotating_frame.*enabled"),
        ({"output__format": "npz"}, "Unknown configuration key.*output.*format"),
    ],
)
def test_keys_implied_by_other_keys_are_refused(tmp_path, changes, message):
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, config_with(**changes))


@pytest.mark.parametrize(
    "directivity, message",
    [
        ({"kind": "arc", "samples": [5]}, "angular_span_deg"),
        ({"kind": "circle", "samples": [8, 2]}, "samples must be"),
        ({"kind": "circle", "samples": [8], "plane_normal": [0.0, 0.0, 0.0]}, "nonzero length"),
        ({"kind": "circle", "samples": [8], "bands": "tenth_octave"}, "bands"),
    ],
)
def test_wrong_directivity_receivers_are_refused(tmp_path, directivity, message):
    receiver = {"type": "directivity", "directivity": {"center_m": [0.0, 0.0, 0.0], "radius_m": 2.0, **directivity}}
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, config_with(receiver=receiver))


def test_check_config_reports_without_running(tmp_path, capsys):
    good = write_config(BASE, tmp_path / "good.yml")
    assert run_aconeko([str(good), "--check-config"]) == 0
    assert "config OK" in capsys.readouterr().out

    bad = write_config(config_with(source__hdf5__strdie=9), tmp_path / "bad.yml")
    assert run_aconeko([str(bad), "--check-config"]) == 1
    error = capsys.readouterr().err
    assert "[aconeko] ERROR:" in error and "source.hdf5" in error and "strdie" in error
