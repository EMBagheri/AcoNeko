#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

show_plots=false
if [[ "${1:-}" == "--show" ]]; then
  show_plots=true
elif [[ "${1:-}" != "" ]]; then
  echo "Usage: ./run.sh [--show]" >&2
  exit 2
fi

python generate_input.py

if command -v run_aconeko >/dev/null 2>&1; then
  run_aconeko config.yml
elif command -v run_aconeko >/dev/null 2>&1; then
  run_aconeko config.yml
else
  python -m aconeko.run_aconeko config.yml
fi

if [[ "${show_plots}" == true ]]; then
  python compare_solution.py
else
  python compare_solution.py --no-show
fi
