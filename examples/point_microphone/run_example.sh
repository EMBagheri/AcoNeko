#!/usr/bin/env bash
# Runs the point microphone example
set -euo pipefail
cd "$(dirname "$0")"

# Synthetic cylinder source with a 100 Hz lift
python3 ../create_artificial_source.py --n-steps 2000 --dt 0.001 --frequency 100
# Signals at two point microphones
run_aconeko point_microphone.yml
# WAV file of the first microphone, amplified 500 times
run_aconeko wav point_microphone_signal.npz 500

echo "Listen to point_microphone_signal.wav, or look at the spectrum with: plot_spectrum"
