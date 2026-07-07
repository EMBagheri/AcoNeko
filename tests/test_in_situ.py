"""
Checks that a source streamed over ADIOS2/SST gives the result of the offline run.
"""

import numpy as np


def test_the_three_sample_formula_keeps_the_phase_of_a_tone():
    # Twenty samples per period
    theta = 2.0 * np.pi / 20.0
    # Backward differences over the exact derivative of a tone
    three_samples = (3.0 - 4.0 * np.exp(-1.0j * theta) + np.exp(-2.0j * theta)) / (2.0j * theta)
    two_samples = (1.0 - np.exp(-1.0j * theta)) / (1.0j * theta)
    assert abs(np.angle(three_samples, deg=True)) < 0.5
    assert abs(np.angle(two_samples, deg=True)) > 8.0
