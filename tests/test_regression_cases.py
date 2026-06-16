from __future__ import annotations

import sys
from pathlib import Path

import pytest

REGRESSION_CASES = [
    "curle_single_point_sinusoidal",
    "curle_multiple_points",
    "fwh_rotating_loading_only",
    "fwh_rotating_thickness_only",
    "fwh_rotating_combined",
]


@pytest.mark.regression
@pytest.mark.parametrize("case_name", REGRESSION_CASES)
def test_regression_case(case_name: str, regression_tree: Path, command_runner) -> None:
    case_dir = regression_tree / case_name
    command_runner([sys.executable, "generate_input.py"], cwd=case_dir)
    command_runner([sys.executable, "-m", "aco_neko.run_aco_neko", "config.yml"], cwd=case_dir)
    command_runner([sys.executable, "compare_solution.py", "--no-show"], cwd=case_dir)
