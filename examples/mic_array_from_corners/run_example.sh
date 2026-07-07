#!/usr/bin/env bash
# Runs the planar microphone array example
set -euo pipefail
cd "$(dirname "$0")"

python3 ../create_artificial_source.py --n-steps 400 --dt 0.001 --frequency 20
# Plane of 20 x 20 microphones, its .xdmf file opens in ParaView
run_aconeko mic_array_from_corners.yml
# in parallel: mpirun -np 4 run_aconeko mic_array_from_corners.yml
