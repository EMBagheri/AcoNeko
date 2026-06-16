#!/usr/bin/env bash
# Curle's analogy on a source file streamed over ADIOS2/SST by a mock CFD
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)/src:${PYTHONPATH:-}"
echo "Start the ADIOS2 writer first, then this receiver will read CurleStream."
python -m aco_neko.run_aco_neko adios2_streaming.yml
