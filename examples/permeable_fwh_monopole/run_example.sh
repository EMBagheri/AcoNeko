#!/usr/bin/env bash
# Runs the permeable FW-H example of a monopole
set -euo pipefail
cd "$(dirname "$0")"

# Exact monopole field on a sphere of radius 0.5 m
python3 generate_input.py
# Pressure at the microphone 2 m away
run_aconeko permeable_fwh_monopole.yml
# Amplitude in the complete part of the signal
python3 -c "
import numpy as np
data = np.load('permeable_monopole_signal.npz')
start, end = data['time_complete'].ravel()
complete = (data['time_vector'] >= start) & (data['time_vector'] <= end)
print('amplitude at the microphone:', np.abs(data['p_acou'][0, complete]).max(), 'Pa')
"
# The source in ParaView: create_xdmf permeable_monopole_source.h5 --kind source
