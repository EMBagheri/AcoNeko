#!/usr/bin/env bash
# Permeable FW-H on the surfaces of surfaces.json streamed by a mock CFD
set -euo pipefail
cd "$(dirname "$0")"

# Solver in the background, both programs in this folder for the SST contact file
run_aconeko config.yml &
solver=$!
# Exact field of a monopole on the surfaces, 81 steps
aconeko-permeable-stream-source --surfaces surfaces.json \
  --io-name permeable_fwh_example_io --stream-name PermeableFwhExample \
  --density-mode constant --density 1.0 --frequency 50.0 --dt 5.0e-4 --start-time=-1.0e-2 --steps 81
wait "$solver"
