#!/usr/bin/env bash
# Runs the rotating cylinder example with FW-H
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)/src:${PYTHONPATH:-}"
python ../create_artificial_source.py --output cyl_boundary_layer.h5 --xdmf cyl_boundary_layer.xdmf --n-steps 1000 --dt 0.001 --n-theta 96 --n-z 48
python -m aco_neko.run_aco_neko mic_array_fwh_rotating_cylinder.yml
