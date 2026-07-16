"""
Resamples the source steps in time with one polyphase FIR filter, or passes them through 1:1.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import firwin, freqz, kaiserord

from .errors import InterpolationError


@dataclass(frozen=True)
class FirDesign:
    up: int
    down: int
    coefficients: np.ndarray
    group_delay: int
    acoustic_dt: float
    passband_hz: float
    passband_ripple_db: float
    measured_stopband_db: float


@dataclass(frozen=True)
class ResamplingSchedule:
    input_count: int
    output_indices: np.ndarray
    output_times: np.ndarray
    output_count: int
    first_output_time: float


def exact_resampling_ratio(
    source_dt: float,
    acoustic_dt: float,
    *,
    fixed_dt_tolerance: float,
    max_denominator: int,
) -> tuple[int, int]:
    """
    Upsampling factor L and downsampling factor M of the exact ratio M/L of acoustic_dt to source_dt.
    The fraction may differ from acoustic_dt/source_dt by at most fixed_dt_tolerance. L is at most max_denominator.
    """

    source_dt = float(source_dt)
    acoustic_dt = float(acoustic_dt)
    if not np.isfinite(source_dt) or not np.isfinite(acoustic_dt) or min(source_dt, acoustic_dt) <= 0.0:
        raise InterpolationError("resampling-cadence", "source_dt and acoustic_dt must be finite and positive")
    if not np.isfinite(fixed_dt_tolerance) or fixed_dt_tolerance <= 0.0:
        raise InterpolationError("resampling-cadence", "fixed_dt_tolerance must be finite and positive")
    dt_ratio = acoustic_dt / source_dt  # M/L
    fraction = Fraction(dt_ratio).limit_denominator(int(max_denominator))
    if abs(float(fraction) - dt_ratio) > float(fixed_dt_tolerance):
        raise InterpolationError(
            "resampling-rational",
            f"acoustic_dt/source_dt={dt_ratio:.17g} is not a small exact rational within tolerance={fixed_dt_tolerance:.17g}",
        )
    return int(fraction.denominator), int(fraction.numerator)


def design_fir(
    *,
    source_dt: float,
    acoustic_dt: float,
    passband_hz: float,
    transition_hz: float,
    attenuation_db: float,
    fixed_dt_tolerance: float,
    max_denominator: int,
) -> FirDesign:
    """
    Designs the Kaiser low-pass FIR filter of odd length on the upsampled grid.
    The length starts from the Kaiser estimate and grows by two taps until the stopband attenuation reaches attenuation_db.
    The passband is clipped to the acoustic Nyquist frequency.
    The stopband starts one transition_hz above the passband and must lie below the Nyquist frequency of both timesteps.
    """

    up, down = exact_resampling_ratio(
        source_dt,
        acoustic_dt,
        fixed_dt_tolerance=fixed_dt_tolerance,
        max_denominator=max_denominator,
    )
    acoustic_nyquist = 0.5 / float(acoustic_dt)
    source_nyquist = 0.5 / float(source_dt)
    bands = np.asarray((passband_hz, acoustic_nyquist), dtype=np.float64)
    if not np.all(np.isfinite(bands)) or np.any(bands <= 0.0):
        raise InterpolationError("fir-band", "the passband must be finite and positive")
    passband = float(np.min(bands))
    transition = float(transition_hz)
    attenuation = float(attenuation_db)
    alias_edge = min(source_nyquist, acoustic_nyquist)
    if (
        not np.isfinite(transition)
        or transition <= 0.0
        or passband + transition >= alias_edge
    ):
        raise InterpolationError(
            "fir-band",
            "passband plus a positive transition must stay below the source "
            "and acoustic Nyquist frequencies",
        )
    if not np.isfinite(attenuation) or attenuation <= 0.0:
        raise InterpolationError("fir-attenuation", "stopband attenuation must be finite and positive")
    upsampled_frequency = up / float(source_dt)
    normalized_transition = transition / (0.5 * upsampled_frequency)
    minimum_length, beta = kaiserord(attenuation, normalized_transition)
    length = max(3, int(minimum_length))
    if length % 2 == 0:
        length += 1

    def candidate(candidate_length: int):
        coefficients = np.ascontiguousarray(
            firwin(
                candidate_length,
                passband + 0.5 * transition,
                window=("kaiser", beta),
                pass_zero="lowpass",
                fs=upsampled_frequency,
                scale=True,
            ),
            dtype=np.float64,
        )
        if not np.array_equal(coefficients, coefficients[::-1]):
            # Make the taps exactly symmetric
            coefficients = np.ascontiguousarray(
                0.5 * (coefficients + coefficients[::-1])
            )
        frequencies, response = freqz(
            coefficients, worN=16384, fs=upsampled_frequency
        )
        magnitude = np.maximum(np.abs(response), np.finfo(np.float64).tiny)
        pass_mask = frequencies <= passband
        stop_mask = frequencies >= passband + transition
        pass_db = 20.0 * np.log10(magnitude[pass_mask])
        stop_db = 20.0 * np.log10(magnitude[stop_mask])
        ripple = float(np.max(pass_db) - np.min(pass_db))
        measured_stop = float(-np.max(stop_db))
        return coefficients, ripple, measured_stop

    coefficients, ripple, measured_stop = candidate(length)
    while measured_stop < attenuation:
        length += 2
        coefficients, ripple, measured_stop = candidate(length)
    return FirDesign(
        up,
        down,
        coefficients,
        (length - 1) // 2,
        float(acoustic_dt),
        passband,
        ripple,
        measured_stop,
    )


def derive_schedule(
    input_count: int,
    time_origin: float,
    design: FirDesign,
) -> ResamplingSchedule:
    """
    Indices and times of the acoustic steps whose FIR support lies inside the source steps.
    """

    count = int(input_count)
    if count < 1:
        raise InterpolationError("fir-support", "input_count must be positive")
    g = int(design.group_delay)
    up = int(design.up)
    down = int(design.down)
    last_input_tick = (count - 1) * up
    # First and last output with full FIR support
    first = (g + down - 1) // down
    last = (last_input_tick - g) // down
    minimum = (first * down + g + up - 1) // up + 1
    shortfall = (
        f"needs at least {minimum} input records for group delay g={g}, "
        f"L={up}, M={down}, got {count}"
    )
    if last_input_tick < 2 * g:
        raise InterpolationError(
            "fir-support",
            f"input sequence contains no full-FIR-support output: {shortfall}",
        )
    if last < first:
        raise InterpolationError(
            "fir-support",
            "input sequence contains no acoustic-grid point with full FIR "
            f"support: {shortfall}",
        )
    indices = np.arange(first, last + 1, dtype=np.int64)
    times = float(time_origin) + indices.astype(np.float64) * design.acoustic_dt
    return ResamplingSchedule(count, indices, times, len(indices), float(times[0]))


def half_hann_fade_in(times: np.ndarray, start_time: float, duration: float) -> np.ndarray:
    """
    Half-Hann fade-in from zero at start_time to one after duration.
    """
    values = np.ascontiguousarray(times, dtype=np.float64)
    duration = float(duration)
    if not np.isfinite(duration) or duration < 0.0:
        raise InterpolationError("temporal-fade", "fade-in duration must be finite and nonnegative")
    if duration == 0.0:
        return np.ones_like(values)
    phase = (values - float(start_time)) / duration
    fade = np.ones_like(values)
    fade[phase <= 0.0] = 0.0
    transition = (phase > 0.0) & (phase < 1.0)
    fade[transition] = 0.5 * (1.0 - np.cos(np.pi * phase[transition]))
    return fade
