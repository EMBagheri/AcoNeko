"""
Checks the FIR design and the rational resampling in time of the interpolation.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import resample_poly, upfirdn

from aconeko.interpolation.errors import InterpolationError
from aconeko.interpolation.resampling import (
    TemporalPassthrough,
    TemporalResampler,
    design_fir,
    resolve_passband_hz,
)


def _design(source_dt, acoustic_dt, passband=2.0, transition=4.0, attenuation=60.0):
    return design_fir(
        source_dt=source_dt,
        acoustic_dt=acoustic_dt,
        passband_hz=passband,
        transition_hz=transition,
        attenuation_db=attenuation,
        fixed_dt_tolerance=1.0e-13,
        max_denominator=4096,
    )


def _delay_line_outputs(resampler, record):
    """
    Feeds the records one by one as the interpolator does and returns the outputs.
    """

    delay_length = resampler.delay_length
    outputs, position = [], 0
    for current in range(len(record)):
        while (
            position < resampler.schedule.output_count
            and resampler.ready_input_index(position) <= current
        ):
            window = record[current - delay_length + 1 : current + 1]
            outputs.append(
                resampler.filter_window(
                    window, window_start=current - delay_length + 1, output_position=position
                )
            )
            position += 1
    assert position == resampler.schedule.output_count
    return np.asarray(outputs)


def test_fir_is_odd_symmetric_and_meets_the_attenuation():
    design = _design(0.01, 0.02)
    coefficients = design.coefficients
    assert len(coefficients) % 2 == 1
    assert np.array_equal(coefficients, coefficients[::-1])
    assert design.group_delay == (len(coefficients) - 1) // 2
    assert design.measured_stopband_db >= 60.0
    assert (design.up, design.down) == (1, 2)


@pytest.mark.parametrize(
    "source_dt, acoustic_dt", ((0.01, 0.01), (0.01, 0.02), (0.02, 0.01), (0.01, 0.015))
)
def test_delay_line_equals_filtering_the_whole_record(source_dt, acoustic_dt):
    design = _design(source_dt, acoustic_dt)
    count = 4 * len(design.coefficients) + 7
    rng = np.random.default_rng(3)
    record = rng.standard_normal((count, 2, 3))
    resampler = TemporalResampler(design, count, 0.5, fade_in_duration=0.0)
    outputs = _delay_line_outputs(resampler, record)
    flat = record.reshape(count, -1)
    if design.up == design.down == 1:
        whole = upfirdn(design.coefficients, flat, axis=0)[design.group_delay :]
    else:
        whole = resample_poly(
            flat, design.up, design.down, axis=0, window=design.coefficients, padtype="constant"
        )
    expected = whole[resampler.schedule.output_indices].reshape(outputs.shape)
    np.testing.assert_allclose(outputs, expected, rtol=0.0, atol=1.0e-14)
    np.testing.assert_allclose(
        resampler.schedule.output_times,
        0.5 + resampler.schedule.output_indices * acoustic_dt,
        rtol=0.0,
        atol=1.0e-15,
    )


def test_passband_tone_is_kept_and_stopband_tone_does_not_alias():
    source_dt, acoustic_dt = 0.01, 0.02
    design = _design(source_dt, acoustic_dt)
    count = 600
    time = np.arange(count) * source_dt
    resampler = TemporalResampler(design, count, 0.0, fade_in_duration=0.0)
    kept = _delay_line_outputs(resampler, np.sin(2 * np.pi * 1.0 * time)[:, None])[:, 0]
    out_time = resampler.schedule.output_times
    np.testing.assert_allclose(kept, np.sin(2 * np.pi * 1.0 * out_time), atol=2.0e-3)
    # 49 Hz is above the new Nyquist frequency of 25 Hz and would alias to 1 Hz
    removed = _delay_line_outputs(resampler, np.sin(2 * np.pi * 49.0 * time)[:, None])[:, 0]
    assert np.max(np.abs(removed)) < 1.0e-3


def test_only_outputs_with_full_filter_support_are_produced():
    design = _design(0.01, 0.02)
    g = design.group_delay
    count = 100
    schedule = TemporalResampler(design, count, 0.0, fade_in_duration=0.0).schedule
    indices = schedule.output_indices
    assert np.all(indices * design.down >= g)
    assert np.all(indices * design.down <= (count - 1) * design.up - g)
    assert indices[0] * design.down - design.down < g
    with pytest.raises(InterpolationError, match="fir-support"):
        TemporalResampler(design, 2 * g // design.up, 0.0, fade_in_duration=0.0)


def test_passthrough_returns_each_record_with_the_fade_in():
    passthrough = TemporalPassthrough(0.1, 6, 1.0, fade_in_duration=0.3)
    record = np.arange(6.0)[:, None] + 1.0
    outputs = _delay_line_outputs(passthrough, record)[:, 0]
    fade = np.asarray((0.0, 0.25, 0.75, 1.0, 1.0, 1.0))
    np.testing.assert_allclose(outputs, record[:, 0] * fade, atol=1.0e-15)
    np.testing.assert_allclose(passthrough.schedule.output_times, 1.0 + 0.1 * np.arange(6), atol=1.0e-15)


def test_passband_is_the_smallest_band_and_nyquist_only_when_decimating():
    bands = dict(highest_frequency_of_interest_hz=None, acoustic_mesh_band_hz=8.0, producer_resolved_band_hz=6.0)
    assert resolve_passband_hz(source_dt=0.01, acoustic_dt=0.01, **bands) == 6.0
    assert resolve_passband_hz(source_dt=0.01, acoustic_dt=0.1, **bands) == 5.0
    none = dict(highest_frequency_of_interest_hz=None, acoustic_mesh_band_hz=None, producer_resolved_band_hz=None)
    assert resolve_passband_hz(source_dt=0.01, acoustic_dt=0.005, **none) is None


def test_irrational_cadence_ratio_is_rejected():
    with pytest.raises(InterpolationError, match="resampling-rational"):
        _design(0.01, 0.01 * np.pi)
