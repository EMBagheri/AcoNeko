"""
Checks the FIR design and the rational resampling in time of the interpolation.
"""

from __future__ import annotations

import numpy as np
import pytest

from aconeko.interpolation.errors import InterpolationError
from aconeko.interpolation.resampling import (
    design_fir,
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


def test_fir_is_odd_symmetric_and_meets_the_attenuation():
    design = _design(0.01, 0.02)
    coefficients = design.coefficients
    assert len(coefficients) % 2 == 1
    assert np.array_equal(coefficients, coefficients[::-1])
    assert design.group_delay == (len(coefficients) - 1) // 2
    assert design.measured_stopband_db >= 60.0
    assert (design.up, design.down) == (1, 2)


def test_irrational_cadence_ratio_is_rejected():
    with pytest.raises(InterpolationError, match="resampling-rational"):
        _design(0.01, 0.01 * np.pi)
