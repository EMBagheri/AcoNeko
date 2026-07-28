#!/usr/bin/env python3
"""
Welch PSD of a sampled pressure signal for the spectrum GUI.
"""

from __future__ import annotations

import numpy as np

from ..spectral_toolkit import (
    REFERENCE_PRESSURE_PA,
    WINDOW_NAMES,
    sound_pressure_level,
    welch,
)
from .npz_signal import validate_uniform_time

# Tapers built with scipy.signal.get_window
SCIPY_ONLY_WINDOWS: tuple[str, ...] = ("bartlett", "nuttall", "blackmanharris")

GUI_WINDOW_NAMES: tuple[str, ...] = (
    "hann",
    "hamming",
    "blackman",
    *SCIPY_ONLY_WINDOWS,
    "rectangle",
)


def resolve_taper(window_type: str, n: int) -> np.ndarray:
    """
    Builds the n-point taper of the given window type.
    """

    name = str(window_type).strip().lower()
    if name in WINDOW_NAMES:
        from ..spectral_toolkit import window_taper

        return window_taper(name, n)
    from scipy.signal import get_window

    return np.asarray(get_window(name, int(n)), dtype=float)


def welch_psd(
    time: np.ndarray,
    signal: np.ndarray,
    *,
    window: float,
    overlap: float,
    window_type: str = "hann",
):
    """
    Computes the Welch PSD of a signal and its standard deviation.
    """

    times = np.asarray(time, dtype=float).reshape(-1)
    values = np.asarray(signal, dtype=float).reshape(-1)
    n = times.size
    dt = validate_uniform_time(times, values)
    sample_rate = 1.0 / dt

    if not np.isfinite(window) or window < 2:
        raise ValueError("PSD window must contain at least two samples.")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("PSD overlap must satisfy 0 <= olap < 1.")
    # Largest power of two up to window
    length = 2 ** int(np.floor(np.log2(window)))
    stride = int((1.0 - overlap) * length)
    if stride < 1:
        raise ValueError("PSD overlap leaves a zero-sample window step.")
    # No full segment, return empty arrays
    n_segments = (n - length) // stride + 1
    if n_segments < 1:
        return np.array([]), np.array([]), np.array([]), {}

    taper = resolve_taper(window_type, length)
    frequencies, psd, psd_std, n_segments = welch(
        values,
        sample_rate,
        segment_length=length,
        # Overlap fraction of the integer stride
        overlap=1.0 - stride / float(length),
        window=taper,
        sided="one",
        scaling="density",
        remove_mean=True,
        return_std=True,
    )

    # Sampling and segment data
    info = {
        "n": int(values.size),
        "ntot": int(n),
        "nwin": int(n_segments),
        "N": int(length),
        "fs": sample_rate,
        "fres": sample_rate / length,
        "dt": dt,
        "dT": length * dt,
        "trange": [times[-values.size], times[-1]],
        "trange0": [times[0], times[-1]],
    }
    return frequencies, psd, psd_std, info


def psd_level_db(
    psd: np.ndarray, *, reference_pressure_pa: float = REFERENCE_PRESSURE_PA
) -> np.ndarray:
    """
    Computes the PSD level in dB relative to reference_pressure_pa, without a floor.
    """

    return sound_pressure_level(
        psd, reference_pressure_pa=reference_pressure_pa, floor_db=-np.inf
    )


__all__ = [
    "GUI_WINDOW_NAMES",
    "SCIPY_ONLY_WINDOWS",
    "psd_level_db",
    "resolve_taper",
    "welch_psd",
]
