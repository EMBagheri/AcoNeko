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


def _first_existing_key(data: np.lib.npyio.NpzFile, keys: Iterable[str]):
    for key in keys:
        if key in data.files:
            return key
    return None


def load_npz_signal(file_path: str | Path, field: str | None = None, column: int = 0):
    """
    Loads the time vector and one pressure signal from an NPZ file.
    """

    time, pressure, pressure_key, time_axis = _read_npz_signal_arrays(file_path, field)
    signal = select_signal_column(
        pressure, time.size, column, time_axis=time_axis
    )
    validate_uniform_time(time, signal)
    return time, signal, pressure_key


def load_npz_signals(file_path: str | Path, field: str | None = None):
    """
    Loads all pressure signals of an NPZ file, one column per signal.
    """

    time, pressure, pressure_key, time_axis = _read_npz_signal_arrays(file_path, field)
    arr = np.asarray(pressure)
    if arr.ndim == 1:
        signals = select_signal_column(arr, time.size, time_axis=time_axis)[:, None]
    else:
        axis = _resolve_time_axis(arr, time.size, time_axis)
        signals = np.moveaxis(arr, axis, 0).reshape(time.size, -1).astype(float, copy=False)
    for column in range(signals.shape[1]):
        validate_uniform_time(time, signals[:, column])
    return time, signals, pressure_key


def _read_npz_signal_arrays(file_path: str | Path, field: str | None):
    """
    Reads the time array, the pressure array and its time axis entry.
    """
    with np.load(file_path, allow_pickle=False) as data:
        time_key = _first_existing_key(data, TIME_KEYS)
        if time_key is None:
            raise KeyError(f"No time array found. Tried: {', '.join(TIME_KEYS)}")

        pressure_key = field if field else _first_existing_key(data, PRESSURE_KEYS)
        if pressure_key is None or pressure_key not in data.files:
            raise KeyError(f"No pressure array found. Tried: {', '.join(PRESSURE_KEYS)}")

        time = np.asarray(data[time_key], dtype=float).reshape(-1)
        pressure = np.asarray(data[pressure_key], dtype=float)
        # Optional scalar time axis of the pressure array
        time_axis_key = f"{pressure_key}_time_axis"
        time_axis = None
        if time_axis_key in data.files:
            axis_value = np.asarray(data[time_axis_key])
            if axis_value.shape != () or not np.issubdtype(
                axis_value.dtype, np.integer
            ):
                raise ValueError(
                    f"{time_axis_key} must be a scalar integer axis index."
                )
            time_axis = int(axis_value)
    return time, pressure, pressure_key, time_axis


def select_signal_column(
    array: np.ndarray,
    n_time: int,
    column: int = 0,
    *,
    time_axis: int | None = None,
):
    """
    Returns one signal of a 1D or multidimensional pressure array.
    """

    arr = np.asarray(array)
    if arr.ndim == 1:
        if arr.size != n_time:
            raise ValueError(f"1D pressure array length {arr.size} does not match time length {n_time}.")
        if time_axis not in (None, 0, -1):
            raise ValueError(
                f"time_axis {time_axis} is invalid for a 1D pressure array."
            )
        return arr.astype(float, copy=False)

    time_axis = _resolve_time_axis(arr, n_time, time_axis)
    # Time axis first, other axes flattened into columns
    arr = np.moveaxis(arr, time_axis, 0)
    arr = arr.reshape(n_time, -1)
    if column < 0 or column >= arr.shape[1]:
        raise IndexError(f"column {column} is outside available range 0..{arr.shape[1] - 1}.")
    return arr[:, column].astype(float, copy=False)


def _resolve_time_axis(arr: np.ndarray, n_time: int, time_axis: int | None) -> int:
    """
    Finds the axis of the pressure array that matches the time length.
    """
    # Without metadata, the only axis of time length
    if time_axis is None:
        time_axes = [
            axis for axis, size in enumerate(arr.shape) if size == n_time
        ]
        if not time_axes:
            raise ValueError(
                f"No pressure array axis matches time length {n_time}, "
                f"shape is {arr.shape}."
            )
        if len(time_axes) != 1:
            raise ValueError(
                f"Pressure shape {arr.shape} has ambiguous time axes "
                f"{time_axes}. Store scalar '<field>_time_axis' metadata."
            )
        return time_axes[0]
    if time_axis < 0:
        time_axis += arr.ndim
    if time_axis < 0 or time_axis >= arr.ndim:
        raise ValueError(
            f"time_axis {time_axis} is outside pressure rank {arr.ndim}."
        )
    if arr.shape[time_axis] != n_time:
        raise ValueError(
            f"Pressure time axis {time_axis} has length "
            f"{arr.shape[time_axis]}, not {n_time}."
        )
    return time_axis


def validate_uniform_time(
    time: np.ndarray,
    signal: np.ndarray | None = None,
) -> float:
    """
    Checks the time vector and the signal and returns the uniform timestep.
    """

    samples = np.asarray(time, dtype=float).reshape(-1)
    if samples.size < 2:
        raise ValueError("Time vector must contain at least two samples.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("Time vector contains non-finite values.")

    # Signal length and finite values
    if signal is not None:
        values = np.asarray(signal).reshape(-1)
        if values.size != samples.size:
            raise ValueError(
                f"Signal length {values.size} does not match time length "
                f"{samples.size}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("Signal contains non-finite values.")

    # Strictly increasing and uniform timesteps
    differences = np.diff(samples)
    if np.any(differences <= 0.0):
        raise ValueError("Time vector must be strictly increasing.")
    dt = float(differences[0])
    if not np.allclose(
        differences,
        dt,
        rtol=1.0e-7,
        atol=max(1.0e-15, abs(dt) * 1.0e-12),
    ):
        worst = float(np.max(np.abs(differences - dt)))
        raise ValueError(
            "Time vector must be uniformly sampled, "
            f"first dt={dt:.17g}, maximum deviation={worst:.3g}."
        )
    return dt
