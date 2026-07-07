#!/usr/bin/env bash
# Runs the example on joining two source files
set -euo pipefail
cd "$(dirname "$0")"

# Two source files overlapping from 0.8 s to 1 s
python3 ../create_artificial_source.py --output synthetic_source_part_1.h5 --n-steps 501 --dt 0.002 --start-time 0.0
python3 ../create_artificial_source.py --output synthetic_source_part_2.h5 --n-steps 501 --dt 0.002 --start-time 0.8
# Joined source file and its XDMF file for ParaView
concatenate_sources concatenate_sources.yml
create_xdmf synthetic_source_concatenated.h5 --kind source
# Two point microphones
run_aconeko point_from_concatenated_source.yml
