#!/usr/bin/env python3
"""
Compares the peak frequency and level of the tone of the two cylinder examples.
"""

import argparse
from pathlib import Path

import numpy as np

from aconeko.spectral_toolkit import periodogram, sound_pressure_level

DIAMETER, INFLOW_SPEED, SPAN_RATIO = 0.1, 17.15, 1.2
HERE = Path(__file__).resolve().parent


def tone(path):
    """
    Returns the frequency and level of the shedding tone in the complete part of a signal.
    """

    data = np.load(path)
    time = data["time_vector"]
    start, end = data["time_complete"].ravel()
    keep = (time >= start) & (time <= end)
    frequencies, psd = periodogram(data["p_acou"][0, keep], 1.0 / np.mean(np.diff(time)), window="hann", sided="one", scaling="density")
    df = frequencies[1] - frequencies[0]
    strouhal = frequencies * DIAMETER / INFLOW_SPEED
    # Strouhal numbers between 0.15 and 0.25
    band = np.flatnonzero((strouhal > 0.15) & (strouhal < 0.25))
    peak = band[np.argmax(psd[band])]
    # Peak frequency from a parabola through the log spectrum
    a, b, c = np.log(psd[peak - 1:peak + 2])
    frequency = frequencies[peak] + 0.5 * (a - c) / (a - 2.0 * b + c) * df
    # Level of the five bins around the peak
    return frequency, float(sound_pressure_level(np.sum(psd[peak - 2:peak + 3]) * df))


def main():
    parser = argparse.ArgumentParser(description="Compare the peak frequency and level of the two cylinder examples.")
    # Outputs of the two examples, run them first
    parser.add_argument("curle", nargs="?", default=HERE / "../cylinder_aeolian_incompressible/run/cylinder_aeolian_curle.npz")
    parser.add_argument("fwh", nargs="?", default=HERE / "../cylinder_aeolian_compressible/run/cylinder_aeolian_permeable.npz")
    args = parser.parse_args()
    f_curle, level_curle = tone(args.curle)
    f_fwh, level_fwh = tone(args.fwh)
    # Curle level scaled from the wall span of 1.2 D to the box span of 1.0 D
    level_curle -= 20.0 * np.log10(SPAN_RATIO)
    for name, f, level in (("Curle", f_curle, level_curle), ("permeable FW-H", f_fwh, level_fwh)):
        print(f"{name:15s} {f:7.2f} Hz, St = {f * DIAMETER / INFLOW_SPEED:.3f}, {level:6.1f} dB")
    print(f"difference: {100.0 * (f_curle - f_fwh) / f_fwh:+.1f} % in frequency, {level_curle - level_fwh:+.1f} dB in level")


if __name__ == "__main__":
    main()
