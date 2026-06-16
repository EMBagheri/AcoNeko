#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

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
  bash "${test_dir}/run.sh"
done
