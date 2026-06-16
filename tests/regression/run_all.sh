#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

show_plots=false
if [[ "${1:-}" == "--show" ]]; then
  show_plots=true
elif [[ "${1:-}" != "" ]]; then
  echo "Usage: ./run_all.sh [--show]" >&2
  exit 2
fi

for test_dir in \
  curle_single_point_sinusoidal \
  curle_multiple_points \
  fwh_rotating_loading_only \
  fwh_rotating_thickness_only \
  fwh_rotating_combined
do
  echo "========================================"
  echo "Running ${test_dir}"
  echo "========================================"
  if [[ "${show_plots}" == true ]]; then
    bash "${test_dir}/run.sh" --show
  else
    bash "${test_dir}/run.sh"
  fi
done
