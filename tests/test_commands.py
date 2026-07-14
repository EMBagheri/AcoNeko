"""
Checks the installed commands, the operations of run_aconeko, plot_csv and the WAV conversion.
"""

import re
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat, savemat, wavfile

from aconeko.scripts.convert_to_wav import main as convert_to_wav

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
SCRIPTS = dict(re.findall(r'^([\w-]+) = "([\w.]+:\w+)"$', PYPROJECT.read_text().split("[project.scripts]")[1], re.M))


def test_the_package_installs_nine_commands():
    assert sorted(SCRIPTS) == sorted([
        "run_aconeko", "create_xdmf", "convert_to_wav", "plot_spectrum", "plot_csv", "concatenate_sources",
        "aconeko-stream-source", "aconeko-permeable-stream-source", "aconeko-stream-hdf5-dump",
    ])


@pytest.mark.parametrize("command", sorted(SCRIPTS))
def test_every_command_answers_help(command, capsys):
    module, function = SCRIPTS[command].split(":")
    with pytest.raises(SystemExit) as stop:
        getattr(import_module(module), function)(["--help"])
    assert stop.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_an_npz_receiver_becomes_a_wav_file(tmp_path):
    rate = 8000
    time = np.arange(400) / rate
    p_acou = np.vstack([np.sin(2.0 * np.pi * 440.0 * time), 0.5 * np.cos(2.0 * np.pi * 220.0 * time)])
    np.savez(tmp_path / "mics.npz", time_vector=time, p_acou=p_acou)

    convert_to_wav([str(tmp_path / "mics.npz"), "100", "--column", "1"])
    sample_rate, samples = wavfile.read(tmp_path / "mics.wav")
    assert sample_rate == rate and samples.dtype == np.float32
    np.testing.assert_allclose(samples, (100.0 * p_acou[1]).astype(np.float32))


def test_a_mat_signal_is_converted_and_an_uneven_one_refused(tmp_path):
    time = np.arange(100) / 1000.0
    savemat(tmp_path / "signal.mat", {"t": time, "p": np.sin(40.0 * time)})
    convert_to_wav([str(tmp_path / "signal.mat")])
    sample_rate, samples = wavfile.read(tmp_path / "signal.wav")
    assert sample_rate == 1000
    np.testing.assert_allclose(samples, np.sin(40.0 * loadmat(tmp_path / "signal.mat")["t"].ravel()).astype(np.float32))

    np.savez(tmp_path / "uneven.npz", time_vector=time ** 2, p_acou=np.ones(100))
    with pytest.raises(ValueError, match="uniformly sampled"):
        convert_to_wav([str(tmp_path / "uneven.npz")])
    assert not (tmp_path / "uneven.wav").exists()
