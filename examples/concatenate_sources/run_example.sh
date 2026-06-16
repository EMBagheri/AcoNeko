#!/usr/bin/env bash
# Runs the example on joining two source files
set -euo pipefail

python ../create_artificial_source.py --output cyl_part_1.h5 --xdmf cyl_part_1.xdmf --n-steps 501 --dt 0.002 --start-time 0.0
python ../create_artificial_source.py --output cyl_part_2.h5 --xdmf cyl_part_2.xdmf --n-steps 501 --dt 0.002 --start-time 0.8
# Joined source file and its XDMF file for ParaView
concatenate_sources concatenate_sources.yml
create_xdmf cyl_boundary_layer_concatenated.h5 --kind source || true
run_aco_neko point_from_concatenated_source.yml
