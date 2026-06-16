#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python generate_input.py

if command -v run_aco_neko >/dev/null 2>&1; then
  run_aco_neko config.yml
elif command -v run_aco-Neko >/dev/null 2>&1; then
  run_aco-Neko config.yml
else
  python -m aco_neko.run_aco_neko config.yml
fi

python compare_solution.py --no-show
