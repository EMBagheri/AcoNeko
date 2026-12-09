#!/usr/bin/env python3
"""
Convert MAT/NPZ pressure signals to WAV.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, wavfile

from .npz_signal import load_npz_signal, validate_uniform_time


def load_mat_signal(file_path: str | Path, column: int = 0):
    """
    Loads t and one column of p from a MAT file.
    """
    data = loadmat(file_path)
    if "t" not in data or "p" not in data:
        raise KeyError("MAT file must contain arrays 't' and 'p'.")
    # flatten time array and pick one column of p if multidimensional
    time = np.asarray(data["t"], dtype=float).reshape(-1)
    pressure = np.asarray(data["p"], dtype=float)
    if pressure.ndim == 1:
        signal = pressure.reshape(-1)
    else:
        if pressure.shape[0] == time.size:
            signal = pressure[:, column]
        elif pressure.shape[-1] == time.size:
            signal = pressure.reshape(-1, time.size)[column, :]
        else:
            raise ValueError(f"Could not match pressure shape {pressure.shape} to time length {time.size}.")
    return time, signal


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Convert MAT/NPZ pressure signal to WAV.")
    parser.add_argument("file", help="Input .mat or .npz file")
    # optional amplitude scaling factor
    parser.add_argument("amp_factor", nargs="?", type=float, default=1.0)
    parser.add_argument("--field", default=None, help="NPZ pressure field such as p_acou, p_loading or aco_pressure")
    parser.add_argument("--column", type=int, default=0, help="Receiver/channel column for multi-signal files")
    args = parser.parse_args(argv)

    path = Path(args.file)
    if not path.is_file():
        raise SystemExit(f"Input file not found: {path}")
    ext = path.suffix.lower()
    # load the data based on file extension
    if ext == ".mat":
        time, signal = load_mat_signal(path, args.column)
        field_name = "p"
    elif ext == ".npz":
        time, signal, field_name = load_npz_signal(path, args.field, args.column)
    else:
        raise SystemExit("Unsupported file type. Use .mat or .npz.")

    # check time vector length and uniform sampling
    try:
        dt = validate_uniform_time(time, signal)
    except ValueError as exc:
        raise SystemExit(f"Invalid signal cadence: {exc}") from exc

    out_file = path.with_suffix(".wav")
    # convert to float32 to preserve spectral content (no normalization)
    wavfile.write(out_file, int(round(1.0 / dt)), (signal * args.amp_factor).astype(np.float32))
    print(f"Wrote {out_file}")
    print(f"field={field_name}, sampling_rate={1.0 / dt:.6g} Hz, amp_factor={args.amp_factor}")


if __name__ == "__main__":
    main()
