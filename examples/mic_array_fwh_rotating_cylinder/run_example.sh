#!/usr/bin/env bash
# Runs the rotating cylinder example with FW-H
set -euo pipefail
cd "$(dirname "$0")"

python3 ../create_artificial_source.py --n-steps 400 --dt 0.001 --n-theta 32 --n-z 8 --frequency 20
# Cylinder spinning at 50 rad/s, 20 x 20 microphones on a plane
run_aconeko mic_array_fwh_rotating_cylinder.yml
