"""
Test setup for the package of this checkout in a serial test process.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
REGRESSION_DIR = PROJECT_ROOT / "tests" / "regression"


def command_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}" + env.get("PYTHONPATH", "")
    env.setdefault("MPLBACKEND", "Agg")
    return env


def run_command(command, cwd):
    subprocess.run(command, cwd=cwd, env=command_env(), check=True)


@pytest.fixture
def command_runner():
    return run_command


@pytest.fixture
def regression_tree(tmp_path):
    target = tmp_path / "regression"
    ignore = shutil.ignore_patterns(
        "__pycache__",
        "*.pyc",
        "output.*",
        "input.h5",
        "reference_rotated_geometry.h5",
        "*.png",
    )
    shutil.copytree(REGRESSION_DIR, target, ignore=ignore)
    return target


def pytest_addoption(parser):
    parser.addoption("--run-regression", action="store_true", help="run acoustic regression cases only")


def pytest_collection_modifyitems(config, items):
    run_regression = config.getoption("--run-regression")
    markexpr = str(getattr(config.option, "markexpr", "") or "")

    if run_regression:
        selected = [item for item in items if "regression" in item.keywords]
        deselected = [item for item in items if "regression" not in item.keywords]
        if deselected:
            config.hook.pytest_deselected(items=deselected)
            items[:] = selected
        return

    if "regression" in markexpr:
        return

    selected_args = [str(arg) for arg in config.args]
    regression_selected = any(
        "test_regression_cases.py" in arg.replace("\\", "/")
        or "tests/regression" in arg.replace("\\", "/")
        or arg.replace("\\", "/").endswith("tests/regression")
        for arg in selected_args
    )
    if regression_selected:
        return

    skip = pytest.mark.skip(
        reason="regression tests are skipped by default; use --run-regression, -m regression, or select tests/test_regression_cases.py"
    )
    for item in items:
        if "regression" in item.keywords:
            item.add_marker(skip)
