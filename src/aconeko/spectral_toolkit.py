"""
Tapers, power spectra, fractional-octave bands and sound pressure levels of pressure signals.
"""

from __future__ import annotations

import numpy as np


Array = np.ndarray

# Taper names
WINDOW_NAMES: tuple[str, ...] = ("hann", "hamming", "blackman", "rectangle")

# Reference sound pressure in air
REFERENCE_PRESSURE_PA: float = 2.0e-5

BAND_FRACTIONS: dict[str, int] = {"octave": 1, "third_octave": 3}

_A_WEIGHT_POLES = (20.598997, 107.65265, 737.86223, 12194.217)


def canonical_window(name) -> str:
    """
    Returns the lowercase taper name, or raises ValueError for a name not in WINDOW_NAMES.
    """

    text = str(name).strip().lower()
    if text not in WINDOW_NAMES:
        raise ValueError(
            f"Unsupported spectral window '{name}', supported windows are "
            f"{', '.join(WINDOW_NAMES)}."
        )
    return text


def window_taper(name, n: int) -> Array:
    """
    Returns the n-point periodic taper of a named window.
    A taper array of length n is returned as it is.
    """

    count = int(n)
    if count < 1:
        raise ValueError(f"window length must be at least 1, got {count}.")
    if not isinstance(name, str):
        taper = np.asarray(name, dtype=float)
        if taper.ndim != 1 or taper.size != count:
            raise ValueError(
                f"a precomputed taper must be a 1D array of length {count}, "
                f"got shape {taper.shape}."
            )
        if not np.all(np.isfinite(taper)):
            raise ValueError("a precomputed taper must be finite.")
        return taper
    resolved = canonical_window(name)
    if resolved == "rectangle":
        return np.ones(count, dtype=float)
    theta = 2.0 * np.pi * np.arange(count, dtype=float) / float(count)
    if resolved == "hann":
        return 0.5 - 0.5 * np.cos(theta)
    if resolved == "hamming":
        return 0.54 - 0.46 * np.cos(theta)
    # Classic Blackman taper
    return 0.42 - 0.5 * np.cos(theta) + 0.08 * np.cos(2.0 * theta)


def _as_signal_matrix(values: Array, n_times: int) -> tuple[Array, bool]:
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        if values.size != n_times:
            raise ValueError("values must have shape (n_times,) or (n_times, n_signals).")
        return values[:, None], True
    if values.ndim != 2 or values.shape[0] != n_times:
        raise ValueError("values must have shape (n_times,) or (n_times, n_signals).")
    return values, False


def complete_samples(times: Array, values: Array, time_complete: Array) -> Array:
    """
    Returns the samples of each receiver inside its time_complete range, cut to the shortest range.

    Parameters
    ----------
    times : ndarray
        Times of the samples, shape (n_times,).
    values : ndarray
        Signal of each receiver, shape (n_times, n_receivers).
    time_complete : ndarray
        Complete range of all receivers, shape (2,), or of each receiver, shape (n_receivers, 2).

    Returns
    -------
    ndarray
        Samples from the start of each range, shape (n_complete, n_receivers).
    """

    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    ranges = np.asarray(time_complete, dtype=float).reshape(-1, 2)
    if ranges.shape[0] not in (1, values.shape[1]):
        raise ValueError(f"time_complete has {ranges.shape[0]} rows for {values.shape[1]} receivers.")
    inside = (times[:, None] >= ranges[:, 0]) & (times[:, None] <= ranges[:, 1])
    inside = np.broadcast_to(inside, values.shape)
    counts = np.sum(inside, axis=0)
    if np.min(counts) == 0:
        raise ValueError(f"receiver {int(np.argmin(counts))} has no sample inside its time_complete range.")
    if np.min(counts) == times.size:
        return values
    rows = np.argmax(inside, axis=0)[None, :] + np.arange(np.min(counts))[:, None]
    return np.take_along_axis(values, rows, axis=0)




def _fold_one_sided(power: Array, n: int) -> Array:
    """
    Doubles every rfft bin except DC and the Nyquist bin of an even number of samples.
    """

    folded = power.copy()
    last = power.shape[0] - 1
    if n % 2 == 0:
        if last >= 1:
            folded[1:last] *= 2.0
    else:
        folded[1:] *= 2.0
    return folded


def periodogram(
    values: Array,
    sample_rate_hz: float,
    *,
    window: str = "hann",
    sided: str = "one",
    scaling: str = "density",
    remove_mean: bool = True,
):
    """
    Computes the power spectrum of a signal with uniform samples.

    Parameters
    ----------
    values : ndarray
        Signal, shape (n_times,) or (n_times, n_signals).
    sample_rate_hz : float
        Sampling rate.
    window : str or ndarray, optional
        Taper name or taper array (default is hann).
    sided : str, optional
        one or two (default is one).
    scaling : str, optional
        density for Pa^2/Hz or spectrum for Pa^2 per bin (default is density).
    remove_mean : bool, optional
        Subtract the mean before the taper (default is True).

    Returns
    -------
    frequencies : ndarray
        rfft frequencies from DC.
    power : ndarray
        Power of each frequency and signal.
    """

    rate = float(sample_rate_hz)
    if not np.isfinite(rate) or rate <= 0.0:
        raise ValueError("sample_rate_hz must be finite and positive.")
    sided_text = str(sided).strip().lower()
    if sided_text not in {"one", "two"}:
        raise ValueError(f"sided must be 'one' or 'two', got '{sided}'.")
    scaling_text = str(scaling).strip().lower()
    if scaling_text not in {"density", "spectrum"}:
        raise ValueError(f"scaling must be 'density' or 'spectrum', got '{scaling}'.")

    values = np.asarray(values, dtype=float)
    n_times = values.shape[0] if values.ndim else 0
    matrix, squeeze = _as_signal_matrix(values, n_times)
    n = int(matrix.shape[0])
    if n < 2:
        raise ValueError("periodogram needs at least 2 time samples.")

    taper = window_taper(window, n)
    demeaned = matrix - np.mean(matrix, axis=0, keepdims=True) if remove_mean else matrix
    spectrum = np.fft.rfft(taper[:, None] * demeaned, axis=0)
    power = np.abs(spectrum) ** 2
    if scaling_text == "density":
        power = power / (rate * float(np.sum(taper * taper)))
    else:
        power = power / (float(np.sum(taper)) ** 2)
    if sided_text == "one":
        power = _fold_one_sided(power, n)
    frequencies = np.fft.rfftfreq(n, d=1.0 / rate)
    if squeeze:
        power = power[:, 0]
    return frequencies, power


def welch(
    values: Array,
    sample_rate_hz: float,
    *,
    segment_length: int,
    overlap: float = 0.5,
    window: str = "hann",
    sided: str = "one",
    scaling: str = "density",
    remove_mean: bool = True,
    return_std: bool = False,
):
    """
    Averages the periodograms of overlapping segments of a signal.
    Only whole segments are used, without zero padding.
    The other parameters are those of periodogram.

    Parameters
    ----------
    segment_length : int
        Samples per segment.
    overlap : float, optional
        Fraction of a segment shared with the next one, from 0 up to 1 (default is 0.5).
    return_std : bool, optional
        If True, the standard deviation of the segment periodograms is returned as well (default is False).

    Returns
    -------
    frequencies, psd : ndarray
        Frequencies of a segment and the mean power over the segments.
    n_segments : int
        Number of segments.
    """

    rate = float(sample_rate_hz)
    if not np.isfinite(rate) or rate <= 0.0:
        raise ValueError("sample_rate_hz must be finite and positive.")
    length = int(segment_length)
    if length < 2:
        raise ValueError(f"segment_length must be at least 2, got {length}.")
    fraction = float(overlap)
    if not (0.0 <= fraction < 1.0):
        raise ValueError(f"overlap must satisfy 0 <= overlap < 1, got {fraction}.")
    stride = int(round((1.0 - fraction) * length))
    if stride < 1:
        raise ValueError("overlap leaves a zero-sample segment stride.")

    values = np.asarray(values, dtype=float)
    n_times = values.shape[0] if values.ndim else 0
    matrix, squeeze = _as_signal_matrix(values, n_times)
    n = int(matrix.shape[0])
    if n < length:
        raise ValueError(
            f"welch needs at least segment_length={length} samples, got {n}."
        )
    n_segments = (n - length) // stride + 1

    total = None
    total_squares = None
    for index in range(n_segments):
        start = index * stride
        segment = matrix[start:start + length]
        _, power = periodogram(
            segment,
            rate,
            window=window,
            sided=sided,
            scaling=scaling,
            remove_mean=remove_mean,
        )
        power = power if power.ndim == 2 else power[:, None]
        if total is None:
            total = power.copy()
            total_squares = power * power
        else:
            total += power
            total_squares += power * power
    psd = total / float(n_segments)
    frequencies = np.fft.rfftfreq(length, d=1.0 / rate)

    if return_std:
        if n_segments < 2:
            deviation = np.full(psd.shape, np.nan)
        else:
            variance = (total_squares - n_segments * psd * psd) / float(n_segments - 1)
            deviation = np.sqrt(np.maximum(variance, 0.0))
        if squeeze:
            return frequencies, psd[:, 0], deviation[:, 0], int(n_segments)
        return frequencies, psd, deviation, int(n_segments)
    if squeeze:
        return frequencies, psd[:, 0], int(n_segments)
    return frequencies, psd, int(n_segments)




def octave_band_centers(fraction: int, f_min_hz: float, f_max_hz: float) -> Array:
    """
    Returns the base-2 centers of the 1/fraction octave bands from f_min_hz to f_max_hz.
    """

    b = int(fraction)
    if b not in (1, 3):
        raise ValueError(f"fraction must be 1 for 1/1 octave or 3 for 1/3 octave, got {b}.")
    low = float(f_min_hz)
    high = float(f_max_hz)
    if not (np.isfinite(low) and np.isfinite(high)) or low <= 0.0 or high <= low:
        raise ValueError("require 0 < f_min_hz < f_max_hz, both finite.")
    k_low = int(np.ceil(b * np.log2(low / 1000.0) - 1.0e-9))
    k_high = int(np.floor(b * np.log2(high / 1000.0) + 1.0e-9))
    if k_high < k_low:
        return np.zeros(0, dtype=float)
    orders = np.arange(k_low, k_high + 1, dtype=float)
    return 1000.0 * np.power(2.0, orders / float(b))


def octave_band_edges(fraction: int, centers: Array) -> tuple[Array, Array]:
    """
    Returns the band edges below and above each center.
    """

    b = int(fraction)
    if b not in (1, 3):
        raise ValueError(f"fraction must be 1 or 3, got {b}.")
    centers = np.asarray(centers, dtype=float)
    half = np.power(2.0, 1.0 / (2.0 * b))
    return centers / half, centers * half


def _bin_width(frequencies: Array, bin_width_hz: float | None) -> float:
    if bin_width_hz is None:
        spacing = np.diff(frequencies)
        width = float(np.mean(spacing))
        if width <= 0.0 or not np.allclose(spacing, width, rtol=1.0e-6, atol=0.0):
            raise ValueError("bin_width_hz is needed for a non-uniform frequency grid.")
        return width
    width = float(bin_width_hz)
    if not np.isfinite(width) or width <= 0.0:
        raise ValueError("bin_width_hz must be finite and positive.")
    return width


def band_power(
    frequencies: Array,
    psd: Array,
    lower_hz: Array,
    upper_hz: Array,
    *,
    bin_width_hz: float | None = None,
):
    """
    Integrates a one-sided PSD from lower_hz to upper_hz for each band.
    Every bin counts with the part of its width inside the band.
    Returns the band power, shape (n_bands,) or (n_bands, n_signals).
    """

    frequencies = np.asarray(frequencies, dtype=float)
    if frequencies.ndim != 1 or frequencies.size < 2:
        raise ValueError("frequencies must be a 1D array of at least two bins.")
    density = np.asarray(psd, dtype=float)
    squeeze = density.ndim == 1
    if squeeze:
        density = density[:, None]
    if density.shape[0] != frequencies.size:
        raise ValueError("psd must have shape (n_frequencies,) or (n_frequencies, n_signals).")
    width = _bin_width(frequencies, bin_width_hz)

    lower = np.atleast_1d(np.asarray(lower_hz, dtype=float))
    upper = np.atleast_1d(np.asarray(upper_hz, dtype=float))
    if lower.shape != upper.shape:
        raise ValueError("lower_hz and upper_hz must have the same shape.")

    bin_low = frequencies - 0.5 * width
    bin_high = frequencies + 0.5 * width
    overlap = np.minimum(bin_high[None, :], upper[:, None]) - np.maximum(
        bin_low[None, :], lower[:, None]
    )
    weights = np.clip(overlap, 0.0, None)
    powers = weights @ density
    if squeeze:
        return powers[:, 0]
    return powers


def octave_band_spectrum(
    frequencies: Array,
    psd: Array,
    *,
    fraction: int = 3,
    f_min_hz: float | None = None,
    f_max_hz: float | None = None,
    bin_width_hz: float | None = None,
):
    """
    Returns the centers, edges and power of the fractional-octave bands of a PSD.
    By default the bands span the positive frequencies of the PSD.
    """

    frequencies = np.asarray(frequencies, dtype=float)
    positive = frequencies[frequencies > 0.0]
    if positive.size == 0:
        raise ValueError("no positive frequencies to band-aggregate.")
    low = float(positive[0]) if f_min_hz is None else float(f_min_hz)
    high = float(frequencies[-1]) if f_max_hz is None else float(f_max_hz)
    centers = octave_band_centers(fraction, low, high)
    lower, upper = octave_band_edges(fraction, centers)
    powers = band_power(frequencies, psd, lower, upper, bin_width_hz=bin_width_hz)
    return centers, lower, upper, powers




def sound_pressure_level(
    mean_square_pa2: Array,
    *,
    reference_pressure_pa: float = REFERENCE_PRESSURE_PA,
    floor_db: float = -400.0,
):
    """
    Converts mean square pressure to dB re reference_pressure_pa.
    Silent values get floor_db.
    """

    reference = float(reference_pressure_pa)
    if not np.isfinite(reference) or reference <= 0.0:
        raise ValueError("reference_pressure_pa must be finite and positive.")
    power = np.asarray(mean_square_pa2, dtype=float)
    if np.any(power < 0.0):
        raise ValueError("mean_square_pa2 must be non-negative.")
    with np.errstate(divide="ignore"):
        level = 10.0 * np.log10(power / (reference * reference))
    return np.where(power > 0.0, level, float(floor_db))


def a_weighting_db(frequencies_hz: Array) -> Array:
    """
    A-weighting in dB of each frequency.
    DC gets minus infinity.
    """

    f = np.asarray(frequencies_hz, dtype=float)
    if np.any(f < 0.0):
        raise ValueError("frequencies_hz must be non-negative.")
    f1, f2, f3, f4 = _A_WEIGHT_POLES

    def _response(values):
        squared = values * values
        numerator = (f4 * f4) * squared * squared
        denominator = (
            (squared + f1 * f1)
            * np.sqrt((squared + f2 * f2) * (squared + f3 * f3))
            * (squared + f4 * f4)
        )
        return numerator / denominator

    offset = -20.0 * np.log10(_response(np.array(1000.0)))
    with np.errstate(divide="ignore"):
        level = 20.0 * np.log10(_response(f)) + offset
    return np.where(f > 0.0, level, -np.inf)


def apply_a_weighting(frequencies_hz: Array, psd: Array) -> Array:
    """
    Multiplies a PSD or band power by the A-weighting of each frequency.
    """

    gain = np.power(10.0, a_weighting_db(frequencies_hz) / 10.0)
    density = np.asarray(psd, dtype=float)
    if density.ndim == 2:
        return density * gain[:, None]
    return density * gain


def band_levels(
    frequencies: Array,
    psd: Array,
    *,
    fraction: int = 3,
    f_min_hz: float | None = None,
    f_max_hz: float | None = None,
    reference_pressure_pa: float = REFERENCE_PRESSURE_PA,
    a_weighted: bool = False,
    bin_width_hz: float | None = None,
):
    """
    Returns the center frequencies and levels in dB of the fractional-octave bands of a PSD.
    With a_weighted the PSD is A-weighted before the bands are summed.
    """

    density = psd
    if a_weighted:
        density = apply_a_weighting(frequencies, psd)
    centers, _lower, _upper, powers = octave_band_spectrum(
        frequencies,
        density,
        fraction=fraction,
        f_min_hz=f_min_hz,
        f_max_hz=f_max_hz,
        bin_width_hz=bin_width_hz,
    )
    return centers, sound_pressure_level(
        powers, reference_pressure_pa=reference_pressure_pa
    )


def overall_level(
    frequencies: Array,
    psd: Array,
    *,
    reference_pressure_pa: float = REFERENCE_PRESSURE_PA,
    a_weighted: bool = False,
    f_min_hz: float | None = None,
    f_max_hz: float | None = None,
    bin_width_hz: float | None = None,
):
    """
    Returns the level in dB of the PSD summed over the bins from f_min_hz to f_max_hz, each bin with its whole width.
    By default every bin counts, the DC bin too.
    """

    frequencies = np.asarray(frequencies, dtype=float)
    density = psd
    if a_weighted:
        density = apply_a_weighting(frequencies, psd)
    density = np.asarray(density, dtype=float)
    if frequencies.ndim != 1 or frequencies.size < 2:
        raise ValueError("frequencies must be a 1D array of at least two bins.")
    if density.shape[0] != frequencies.size:
        raise ValueError("psd must have shape (n_frequencies,) or (n_frequencies, n_signals).")
    low = float(frequencies[0]) if f_min_hz is None else float(f_min_hz)
    high = float(frequencies[-1]) if f_max_hz is None else float(f_max_hz)
    inside = (frequencies >= low) & (frequencies <= high)
    powers = _bin_width(frequencies, bin_width_hz) * np.sum(density[inside], axis=0, keepdims=True)
    return sound_pressure_level(powers, reference_pressure_pa=reference_pressure_pa)[0]
