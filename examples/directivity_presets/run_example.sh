#!/usr/bin/env bash
# Runs the directivity example
set -euo pipefail
cd "$(dirname "$0")"

# Synthetic cylinder source with a 100 Hz lift
python3 ../create_artificial_source.py --n-steps 400 --dt 0.001 --n-theta 48 --n-z 12 --frequency 100
# 37 microphones on a half circle
run_aconeko directivity_presets.yml
# Head of the polar table of band levels
head -n 12 directivity_arc_polar.csv | cut -c 1-100
