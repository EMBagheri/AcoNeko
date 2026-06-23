#!/usr/bin/env bash
# Runs the point microphone example
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)/src:${PYTHONPATH:-}"
python ../create_artificial_source.py --output synthetic_source.h5 --xdmf synthetic_source.xdmf --n-steps 2000 --dt 0.001 --n-theta 96 --n-z 48 --dominant-frequency 400
python -m aconeko.run_aconeko point_microphone.yml
convert_to_wav point_microphone_signal.npz 500
