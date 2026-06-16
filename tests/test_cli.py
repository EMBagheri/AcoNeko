from __future__ import annotations

import shutil
import subprocess

import pytest


@pytest.mark.parametrize(
    "command",
    [
        "run_aco_neko",
        "aco_neko",
        "create_xdmf",
        "convert_to_wav",
        "plot_spectrum",
        "plot_csv",
        "concatenate_sources",
        "run_aco-Neko",
        "convert2wav",
        "spec_plot",
        "csv_plotter",
        "mic_array_2_xdmf",
        "create_source_xdmf",
        "create_sourceXDMF",
    ],
)
def test_cli_help(command: str) -> None:
    executable = shutil.which(command)
    if executable is None:
        pytest.skip(f"{command} is not installed")
    subprocess.run([executable, "--help"], check=True)
