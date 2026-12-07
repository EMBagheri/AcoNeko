#!/usr/bin/env bash
# Curle's analogy on a source file streamed over ADIOS2/SST by a mock CFD
set -euo pipefail
cd "$(dirname "$0")"

# Synthetic cylinder source with a 20 Hz lift
python3 ../create_artificial_source.py --n-steps 400 --dt 0.001 --frequency 20
# Solver in the background, both programs in this folder for the SST contact file
run_aconeko adios2_streaming.yml &
solver=$!
# Mock CFD streaming the source file
aconeko-stream-source synthetic_source.h5 --stream-name CurleStream --io-name curle_insitu_io
wait "$solver"
