#!/usr/bin/env bash
# Runs the planar microphone array example
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)/src:${PYTHONPATH:-}"
python ../create_artificial_source.py --output synthetic_source.h5 --xdmf synthetic_source.xdmf --n-steps 1000 --dt 0.001 --n-theta 96 --n-z 48
python -m aconeko.run_aconeko mic_array_from_corners.yml
# in parallel: mpirun -np 4 run_aconeko mic_array_from_corners.yml
