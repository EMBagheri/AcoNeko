from __future__ import annotations

import os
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
    ],
)
def test_cli_help(command):
    executable = shutil.which(command)
    if executable is None:
        pytest.skip(f"{command} is not installed")

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    subprocess.run([executable, "--help"], env=env, check=True)
