"""
Resamples the source steps in time with one polyphase FIR filter, or passes them through 1:1.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.signal import firwin, freqz, kaiserord, upfirdn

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


def resolve_passband_hz(
    *,
    source_dt: float,
    acoustic_dt: float,
    highest_frequency_of_interest_hz: float | None,
    acoustic_mesh_band_hz: float | None,
    producer_resolved_band_hz: float | None,
) -> float | None:
    """
    The passband is the smallest of the given bands and, for acoustic_dt larger than source_dt, of the acoustic Nyquist frequency.
    Without a band and without decimation it is None.
    """

    source_dt = float(source_dt)
    acoustic_dt = float(acoustic_dt)
    if (
        not np.isfinite(source_dt)
        or not np.isfinite(acoustic_dt)
        or min(source_dt, acoustic_dt) <= 0.0
    ):
        raise InterpolationError(
            "fir-band", "source_dt and acoustic_dt must be finite and positive"
        )
    limits: list[float] = []
    for value in (
        highest_frequency_of_interest_hz,
        acoustic_mesh_band_hz,
        producer_resolved_band_hz,
    ):
        if value is None:
            continue
        limit = float(value)
        if not np.isfinite(limit) or limit <= 0.0:
            raise InterpolationError(
                "fir-band", "present target-band limits must be finite and positive"
            )
        limits.append(limit)
    if acoustic_dt > source_dt:
        limits.append(0.5 / acoustic_dt)
    return None if not limits else float(min(limits))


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


class TemporalResampler:
    """
    A class to filter every source field with the FIR from a delay line of source steps.
    The outputs follow the schedule of derive_schedule and are multiplied by a half-Hann fade-in of length fade_in_duration.
    """

    def __init__(
        self,
        design: FirDesign,
        input_count: int,
        time_origin: float,
        *,
        fade_in_duration: float,
    ):
        self.design = design
        self.schedule = derive_schedule(input_count, time_origin, design)
        self.fade = half_hann_fade_in(
            self.schedule.output_times, float(time_origin), float(fade_in_duration)
        )
        # Taps times up, padded with zeros
        half_len = self.design.group_delay
        pre_pad = self.design.down - half_len % self.design.down
        pre_remove = (half_len + pre_pad) // self.design.down
        coefficients = np.array(self.design.coefficients, dtype=np.float64, copy=True)
        coefficients *= self.design.up
        post_pad = 0
        wanted = (
            (self.schedule.input_count * self.design.up) // self.design.down
            + bool((self.schedule.input_count * self.design.up) % self.design.down)
            + pre_remove
        )

        def output_length(filter_length: int) -> int:
            extent = (
                (self.schedule.input_count - 1) * self.design.up
                + int(filter_length)
                - 1
            )
            return extent // self.design.down + 1

        while output_length(len(coefficients) + pre_pad + post_pad) < wanted:
            post_pad += 1
        self._window_filter = np.concatenate(
            (
                np.zeros(pre_pad, dtype=np.float64),
                coefficients,
                np.zeros(post_pad, dtype=np.float64),
            )
        )
        self._window_pre_remove = int(pre_remove)

    @property
    def delay_length(self) -> int:
        # Source steps of one polyphase output
        return (len(self.design.coefficients) + self.design.up - 1) // self.design.up

    def ready_input_index(self, output_position: int) -> int:
        """
        Index of the last source step that the output at output_position needs.
        """

        position = int(output_position)
        if position < 0 or position >= self.schedule.output_count:
            raise IndexError(position)
        output_index = int(self.schedule.output_indices[position])
        return int(
            (output_index * self.design.down + self.design.group_delay)
            // self.design.up
        )

    def filter_window(
        self,
        values: np.ndarray,
        *,
        window_start: int,
        output_position: int,
    ) -> np.ndarray:
        """
        Computes one filtered output from the source steps of the delay line, times the fade-in.
        The array values holds the source field of every step in the delay line along its first axis. The index of the first of these steps is window_start.
        """

        source = np.ascontiguousarray(values, dtype=np.float64)
        delay_length = self.delay_length
        if (
            source.ndim < 1
            or source.shape[0] != delay_length
            or not np.all(np.isfinite(source))
        ):
            raise InterpolationError(
                "fir-window",
                "a FIR window must contain exactly "
                f"{delay_length} finite source records for this polyphase design",
            )
        start = int(window_start)
        position = int(output_position)
        if start < 0 or position < 0 or position >= self.schedule.output_count:
            raise InterpolationError("fir-window", "FIR window indices are invalid")
        output_index = int(self.schedule.output_indices[position])
        half_len = self.design.group_delay
        first_numerator = output_index * self.design.down - half_len
        first_support = (
            first_numerator + self.design.up - 1
        ) // self.design.up
        last_support = (output_index * self.design.down + half_len) // self.design.up
        if start > first_support or start + delay_length - 1 < last_support:
            raise InterpolationError(
                "fir-support",
                "the delay line does not contain the complete polyphase tap support",
            )
        trailing_shape = source.shape[1:]
        # Plain convolution without rate change
        if self.design.up == self.design.down == 1:
            flattened = source.reshape(delay_length, -1)
            raw = upfirdn(self.design.coefficients, flattened, axis=0)
            local_center = output_index - start
            raw_index = local_center + self.design.group_delay
            output = raw[raw_index].reshape(trailing_shape)
        else:
            flattened = source.reshape(delay_length, -1)
            if flattened.shape[1] == 0:
                output = np.empty(trailing_shape, dtype=np.float64)
            else:
                raw_index = (
                    (output_index + self._window_pre_remove) * self.design.down
                    - start * self.design.up
                )
                if raw_index <= 0:
                    raise InterpolationError(
                        "fir-index",
                        "translated polyphase convolution index must be positive",
                    )
                # Row 1 is the convolution sample at raw_index
                complete = upfirdn(
                    self._window_filter,
                    flattened,
                    up=self.design.up,
                    down=raw_index,
                    axis=0,
                    mode="constant",
                    cval=0,
                )
                if complete.shape[0] < 2:
                    raise InterpolationError(
                        "fir-index",
                        "translated polyphase convolution sample is outside the delay line",
                    )
                output = complete[1].reshape(trailing_shape)
        output = output * self.fade[position]
        return np.ascontiguousarray(output)


class TemporalPassthrough:
    """
    Passes every source step through at its own time, without a filter, times the fade-in.
    """

    delay_length = 1

    def __init__(
        self,
        source_dt: float,
        input_count: int,
        time_origin: float,
        *,
        fade_in_duration: float,
    ):
        source_dt = float(source_dt)
        count = int(input_count)
        if not np.isfinite(source_dt) or source_dt <= 0.0:
            raise InterpolationError(
                "passthrough-cadence", "source_dt must be finite and positive"
            )
        if count < 1:
            raise InterpolationError("passthrough-support", "input_count must be positive")
        indices = np.arange(count, dtype=np.int64)
        times = float(time_origin) + indices.astype(np.float64) * source_dt
        self.schedule = ResamplingSchedule(
            count,
            indices,
            times,
            count,
            float(times[0]),
        )
        self.fade = half_hann_fade_in(
            self.schedule.output_times,
            float(time_origin),
            float(fade_in_duration),
        )

    def ready_input_index(self, output_position: int) -> int:
        position = int(output_position)
        if position < 0 or position >= self.schedule.output_count:
            raise IndexError(position)
        return position

    def filter_window(
        self,
        values: np.ndarray,
        *,
        window_start: int,
        output_position: int,
    ) -> np.ndarray:
        source = np.ascontiguousarray(values, dtype=np.float64)
        position = int(output_position)
        if (
            source.ndim < 1
            or source.shape[0] != 1
            or not np.all(np.isfinite(source))
            or int(window_start) != position
            or position < 0
            or position >= self.schedule.output_count
        ):
            raise InterpolationError(
                "passthrough-window",
                "a passthrough window must contain its one finite source record",
            )
        output = np.array(source[0], copy=True, order="C")
        output *= self.fade[position]
        return np.ascontiguousarray(output)
