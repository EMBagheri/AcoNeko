#!/usr/bin/env python3
import sys
import os
import numpy as np
from scipy.io import loadmat, wavfile

def usage():
    print("Usage: convert2wav <filename.mat|filename.npz> [amp_factor]")
    print("  <filename> must be either a .mat or .npz file containing time and pressure data.")
    print("  [amp_factor] is an optional floating-point number (default = 1.0)")
    print("               specifying how much to scale the amplitude of the output WAV.")
    sys.exit(1)

def load_mat_file(file_path):
    data = loadmat(file_path)
    t = data.get('t')
    p = data.get('p')
    if t is None or p is None:
        sys.exit("Error: MAT file must contain keys 't' and 'p'.")

    # flatten time array and pick first column of p if multidimensional
    t = np.asarray(t).flatten()
    p = np.asarray(p)
    if p.ndim > 1:
        p = p[:, 0]
    else:
        p = p.flatten()
    return t, p

def load_npz_file(file_path):
    data = np.load(file_path)
    if 'time_vector' not in data or 'aco_pressure' not in data:
        sys.exit("Error: NPZ file must contain keys 'time_vector' and 'aco_pressure'.")
    t = np.asarray(data['time_vector']).flatten()

    # transpose aco_pressure if needed
    p = np.asarray(data['aco_pressure']).T
    if p.ndim > 1:
        p = p[:, 0]
    else:
        p = p.flatten()
    return t, p

def main():
    if len(sys.argv) < 2:
        usage()
    
    file_path = sys.argv[1]
    
    # optional amplitude scaling factor
    if len(sys.argv) > 2:
        try:
            amp_factor = float(sys.argv[2])
        except ValueError:
            sys.exit("Error: amp_factor must be a floating-point number.")
    else:
        amp_factor = 1.0  # Default factor is 1 (no additional scaling)
    
    base, ext = os.path.splitext(file_path)
    ext = ext.lower()
    
    # load the data based on file extension
    if ext == ".mat":
        t, p = load_mat_file(file_path)
    elif ext == ".npz":
        t, p = load_npz_file(file_path)
    else:
        sys.exit("Error: Unsupported file type. Provide a MAT or NPZ file.")
    
    # check time vector length
    if len(t) < 2:
        sys.exit("Error: Time vector is too short to determine a sampling rate.")
    
    # calculate sampling rate assuming uniform sampling
    dt = t[1] - t[0]
    if dt <= 0:
        sys.exit("Error: Invalid time vector. dt must be positive.")
    fs = 1.0 / dt
    
    p_scaled = p * amp_factor
    
    # convert to float32 to preserve spectral content (no normalization)
    p_float = p_scaled.astype(np.float32)
    
    out_file = base + ".wav"
    try:
        wavfile.write(out_file, int(fs), p_float)
        print(f"Successfully converted '{file_path}' to '{out_file}'")
        print(f"Sampling Rate: {fs:.2f} Hz")
        print(f"Applied amplitude scaling factor: {amp_factor}")
    except Exception as e:
        sys.exit(f"Error writing WAV file: {e}")

if __name__ == "__main__":
    main()

