#!/usr/bin/env python3
"""
Reads the time vector and pressure signals of an NPZ file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

TIME_KEYS = ("time", "time_vector", "t", "tau", "t_star")
PRESSURE_KEYS = (
    "p_acou",
    "aco_pressure",
    "p_loading",
    "p_thickness",
    "p",
    "pressure",
    "signal",
)


def _first_existing_key(data: np.lib.npyio.NpzFile, keys: Iterable[str]) -> str | None:
    for key in keys:
        if key in data.files:
            return key
    return None


def load_npz_signal(file_path: str | Path, field: str | None = None, column: int = 0) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Loads the time vector and one pressure signal from an NPZ file.
    """

    with np.load(file_path, allow_pickle=True) as data:
        time_key = _first_existing_key(data, TIME_KEYS)
        if time_key is None:
            raise KeyError(f"No time array found. Tried: {', '.join(TIME_KEYS)}")

        pressure_key = field if field else _first_existing_key(data, PRESSURE_KEYS)
        if pressure_key is None or pressure_key not in data.files:
            raise KeyError(f"No pressure array found. Tried: {', '.join(PRESSURE_KEYS)}")

        time = np.asarray(data[time_key], dtype=float).reshape(-1)
        pressure = np.asarray(data[pressure_key], dtype=float)

    signal = select_signal_column(pressure, time.size, column)
    return time, signal, pressure_key


def select_signal_column(array: np.ndarray, n_time: int, column: int = 0) -> np.ndarray:
    """
    Returns one signal of a 1D or multidimensional pressure array.
    """

    arr = np.asarray(array)
    if arr.ndim == 1:
        if arr.size != n_time:
            raise ValueError(f"1D pressure array length {arr.size} does not match time length {n_time}.")
        return arr.astype(float, copy=False)

    time_axes = [axis for axis, size in enumerate(arr.shape) if size == n_time]
    if not time_axes:
        raise ValueError(f"No pressure array axis matches time length {n_time}, shape is {arr.shape}.")

    arr = np.moveaxis(arr, time_axes[0], 0)
    arr = arr.reshape(n_time, -1)
    if column < 0 or column >= arr.shape[1]:
        raise IndexError(f"column {column} is outside available range 0..{arr.shape[1] - 1}.")
    return arr[:, column].astype(float, copy=False)
