"""
Checks the installed commands, the operations of run_aconeko, plot_csv and the WAV conversion.
"""

import json
import re
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat, savemat, wavfile

from aconeko import run_aconeko
from aconeko.scripts.plot_csv import build_parser as plot_csv_parser, resolve_export_request
from aconeko.scripts.spectral_report import main as spectral_report

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"
SCRIPTS = dict(re.findall(r'^([\w-]+) = "([\w.]+:\w+)"$', PYPROJECT.read_text().split("[project.scripts]")[1], re.M))


def test_the_package_installs_twelve_commands():
    assert sorted(SCRIPTS) == sorted([
        "run_aconeko", "create_xdmf", "convert_to_wav", "plot_spectrum", "plot_csv", "concatenate_sources",
        "aconeko-stream-source", "aconeko-permeable-stream-source", "aconeko-stream-hdf5-dump", "aconeko-spectral-report",
        "aconeko-interpolate", "aconeko-volume-source",
    ])


@pytest.mark.parametrize("command", sorted(SCRIPTS))
def test_every_command_answers_help(command, capsys):
    module, function = SCRIPTS[command].split(":")
    with pytest.raises(SystemExit) as stop:
        getattr(import_module(module), function)(["--help"])
    assert stop.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize("operation, target", run_aconeko.OPERATIONS.items())
def test_run_aconeko_hands_each_operation_its_arguments(monkeypatch, operation, target):
    module, function = target.split(":")
    calls = []
    monkeypatch.setattr(import_module(module), function, lambda argv: calls.append(argv) or 7)
    assert run_aconeko.main([operation, "first", "--flag", "a value"]) == 7
    assert calls == [["first", "--flag", "a value"]]


def test_a_yaml_file_is_solved_and_an_unknown_word_is_refused(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(run_aconeko, "solve_main", lambda argv: calls.append(argv) or 0)
    assert run_aconeko.main(["case.yml", "--check-config"]) == 0
    assert calls == [["case.yml", "--check-config"]]

    assert run_aconeko.main(["slove"]) == 2
    error = capsys.readouterr().err
    assert "unknown operation 'slove'" in error
    assert all(operation in error for operation in run_aconeko.OPERATIONS)


@pytest.mark.parametrize(
    "operation, name", [("wav", "missing.npz"), ("spectral-report", "missing.npz"), ("stream-source", "missing.h5")]
)
def test_a_missing_input_file_stops_a_tool_with_one_line(tmp_path, operation, name):
    with pytest.raises(SystemExit, match=name) as stop:
        run_aconeko.main([operation, str(tmp_path / name)])
    assert "\n" not in str(stop.value.code)


def test_the_help_of_run_aconeko_lists_its_operations(capsys):
    with pytest.raises(SystemExit):
        run_aconeko.main(["--help"])
    out = capsys.readouterr().out
    assert all(operation in out for operation in run_aconeko.OPERATIONS)


def test_plot_csv_exports_next_to_the_state_file(tmp_path):
    state = tmp_path / "profile.json"
    for options, expected in [
        ([f"--state={state}", "--png"], ("png", tmp_path / "profile.png")),
        ([f"--state={state}", "--pdf", "figure"], ("pdf", Path("figure.pdf"))),
        ([f"--state={state}"], None),
    ]:
        assert resolve_export_request(plot_csv_parser().parse_args(options)) == expected
    with pytest.raises(SystemExit, match="require --state"):
        resolve_export_request(plot_csv_parser().parse_args(["--svg"]))


def test_plot_csv_calculators_are_arithmetic_and_a_state_file_runs_no_code(tmp_path):
    from aconeko.scripts.plot_csv_gui import (
        PLOT_STATE_SCHEMA, PLOT_STATE_VERSION, UnsafeCalculatorExpression,
        evaluate_calculator_expression, load_plot_state,
    )

    a = np.array([-3.0, 4.0])
    np.testing.assert_array_equal(evaluate_calculator_expression("np.sqrt(a * a) + 2", {"a": a}), [5.0, 6.0])
    marker = tmp_path / "must-not-exist"
    frame = {
        "file_path": "data.csv", "x_column": "a", "y_column": "b", "x_scale_factor": 1.0, "y_scale_factor": 1.0,
        "x_offset": 0.0, "y_offset": 0.0, "legend": "data", "line_color": "#000000", "line_width": 1.0,
        "marker_type": "None", "marker_size": 5.0, "line_style": "-", "use_right_axis": False,
        "calculators": [{"name": "b", "expression": f"__import__('pathlib').Path({str(marker)!r}).touch()"}],
    }
    state = {
        "schema": PLOT_STATE_SCHEMA, "version": PLOT_STATE_VERSION, "csv_frames": [frame],
        **dict.fromkeys(["x_limits", "y_limits", "y2_limits", "x_label", "y_label", "y2_label", "fig_title"], ""),
        **dict.fromkeys(["x_scale_option", "y_scale_option", "y2_scale_option"], "linear"),
        "font_option": "sans-serif", "font_size": "12", "legend_font_size": "10", "legend_location": "upper left",
        "legend2_location": "upper right", "bold": False, "text_color": "#000000", "axis_thickness": 1.0,
        "tick_thickness": 1.0, "tick_length": 5.0, "enable_right_axis": False, "dpi": 100,
    }
    (tmp_path / "state.json").write_text(json.dumps(state))
    with pytest.raises(UnsafeCalculatorExpression, match="only documented np"):
        load_plot_state(tmp_path / "state.json")
    assert not marker.exists()


def test_an_npz_receiver_becomes_a_wav_file(tmp_path):
    rate = 8000
    time = np.arange(400) / rate
    p_acou = np.vstack([np.sin(2.0 * np.pi * 440.0 * time), 0.5 * np.cos(2.0 * np.pi * 220.0 * time)])
    np.savez(tmp_path / "mics.npz", time_vector=time, p_acou=p_acou)

    run_aconeko.main(["wav", str(tmp_path / "mics.npz"), "100", "--column", "1"])
    sample_rate, samples = wavfile.read(tmp_path / "mics.wav")
    assert sample_rate == rate and samples.dtype == np.float32
    np.testing.assert_allclose(samples, (100.0 * p_acou[1]).astype(np.float32))

    # The pressure may also be named aco_pressure
    np.savez(tmp_path / "aco.npz", time_vector=time, aco_pressure=p_acou, configFile={"output-name": "aco.npz"})
    run_aconeko.main(["wav", str(tmp_path / "aco.npz"), "100"])
    np.testing.assert_allclose(wavfile.read(tmp_path / "aco.wav")[1], (100.0 * p_acou[0]).astype(np.float32))


def test_a_mat_signal_is_converted_and_an_uneven_one_refused(tmp_path):
    time = np.arange(100) / 1000.0
    savemat(tmp_path / "signal.mat", {"t": time, "p": np.sin(40.0 * time)})
    run_aconeko.main(["wav", str(tmp_path / "signal.mat")])
    sample_rate, samples = wavfile.read(tmp_path / "signal.wav")
    assert sample_rate == 1000
    np.testing.assert_allclose(samples, np.sin(40.0 * loadmat(tmp_path / "signal.mat")["t"].ravel()).astype(np.float32))

    np.savez(tmp_path / "uneven.npz", time_vector=time ** 2, p_acou=np.ones(100))
    with pytest.raises(ValueError, match="uniformly sampled"):
        run_aconeko.main(["wav", str(tmp_path / "uneven.npz")])
    assert not (tmp_path / "uneven.wav").exists()


def test_a_signal_shorter_than_a_segment_is_one_segment_and_the_weighted_psd_is_named(tmp_path, capsys):
    time = np.arange(1015) / 8000.0
    np.savez(tmp_path / "short.npz", time_vector=time, p_acou=np.sin(2.0 * np.pi * 440.0 * time)[None, :])
    narrow = tmp_path / "narrow.csv"
    assert spectral_report([str(tmp_path / "short.npz"), "--narrowband-csv", str(narrow), "--a-weighting"]) == 0
    assert "one segment of 1015 samples used" in capsys.readouterr().err
    assert narrow.read_text().startswith("frequency_hz,psd_a_weighted_pa2_per_hz_receiver_0,level_db_a_receiver_0\n")

    # An explicit segment longer than the signal stays an error
    with pytest.raises(SystemExit, match="at least segment_length=2048 samples, got 1015"):
        spectral_report([str(tmp_path / "short.npz"), "--segment-steps", "2048"])
