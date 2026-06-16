#!/usr/bin/env bash
# Runs the example on joining two source files
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)/src:${PYTHONPATH:-}"
python ../create_artificial_source.py --output synthetic_source_part_1.h5 --xdmf synthetic_source_part_1.xdmf --n-steps 501 --dt 0.002 --start-time 0.0 --n-theta 64 --n-z 32
python ../create_artificial_source.py --output synthetic_source_part_2.h5 --xdmf synthetic_source_part_2.xdmf --n-steps 501 --dt 0.002 --start-time 0.8 --n-theta 64 --n-z 32
python -m aco_neko.scripts.concatenate_sources concatenate_sources.yml
python -m aco_neko.scripts.create_xdmf synthetic_source_concatenated.h5 --kind source
python -m aco_neko.run_aco_neko point_from_concatenated_source.yml
