#!/usr/bin/env bash
# Runs the planar microphone array example
set -euo pipefail
cd "$(dirname "$0")"

# Synthetic cylinder source with a 20 Hz lift
python3 ../create_artificial_source.py --n-steps 1000 --dt 0.001 --frequency 20
# Plane of 20 x 20 microphones, its .xdmf file opens in ParaView
run_aconeko mic_array_from_corners.yml
# in parallel: mpirun -np 4 run_aconeko mic_array_from_corners.yml
