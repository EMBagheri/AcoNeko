"""
Checks the spectral toolkit, the spectral report command and the PSD of the spectrum GUI.
"""

import subprocess
import sys

import numpy as np
import pytest
from scipy.signal import get_window

from aconeko import spectral_toolkit as st
from aconeko.scripts.psd_welch import GUI_WINDOW_NAMES, welch_psd
from aconeko.scripts.spectral_report import main as spectral_report
from helpers import command_env, run_solver, solver_config, write_source

FS = 2048.0


def noise(n, seed=20260728, columns=1):
    return np.random.default_rng(seed).standard_normal((n, columns))


def test_each_window_has_one_name():
    assert st.WINDOW_NAMES == ("hann", "hamming", "blackman", "rectangle")
    for name in ("hanning", "rectangular", "boxcar", "kaiser"):
        with pytest.raises(ValueError, match="Unsupported spectral window"):
            st.canonical_window(name)
    for name in ("hann", "hamming", "blackman"):
        np.testing.assert_allclose(st.window_taper(name, 64), get_window(name, 64, fftbins=True), atol=1.0e-14)
    np.testing.assert_array_equal(st.window_taper("rectangle", 64), np.ones(64))


def test_welch_gives_the_white_noise_density_and_checks_its_settings():
    frequencies, psd, segments = st.welch(noise(32768), FS, segment_length=1024, overlap=0.5, window="hann")
    assert segments == 63
    assert np.mean(psd[1:-1, 0]) == pytest.approx(2.0 / FS, rel=0.02)
    np.testing.assert_array_equal(st.welch(noise(4096), FS, segment_length=512)[1], st.welch(noise(4096), FS, segment_length=512)[1])
    with pytest.raises(ValueError, match="overlap must satisfy"):
        st.welch(noise(4096), FS, segment_length=512, overlap=1.0)
    with pytest.raises(ValueError, match="at least segment_length"):
        st.welch(noise(4096), FS, segment_length=8192)


def test_density_keeps_the_mean_square_and_a_tone_keeps_its_amplitude():
    values = noise(2048, seed=17)[:, 0]
    frequencies, psd = st.periodogram(values, FS, window="rectangle", sided="one", scaling="density")
    assert np.sum(psd) * (frequencies[1] - frequencies[0]) == pytest.approx(np.var(values), rel=1.0e-12)

    times = 3.7 + np.arange(1024) / FS
    tone = np.fft.rfftfreq(1024, 1.0 / FS)[31]
    frequencies, power = st.periodogram(3.0 * np.cos(2.0 * np.pi * tone * times), FS, window="hann", sided="one", scaling="spectrum")
    assert power[np.argmin(np.abs(frequencies - tone))] == pytest.approx(0.5 * 3.0**2, rel=1.0e-10)


def test_octave_bands_levels_and_a_weighting():
    centers = st.octave_band_centers(3, 20.0, 20000.0)
    assert 1000.0 in centers
    np.testing.assert_allclose(centers[1:] / centers[:-1], 2.0 ** (1.0 / 3.0), rtol=1.0e-12)
    lower, upper = st.octave_band_edges(3, centers)
    np.testing.assert_allclose(upper[:-1], lower[1:], rtol=1.0e-12)

    frequencies = np.arange(1025.0)
    assert st.band_power(frequencies, np.ones(1025), np.array([100.5]), np.array([300.5]))[0] == pytest.approx(200.0, rel=1.0e-12)
    psd = np.full((1025, 2), 1.0e-6)
    _, levels = st.band_levels(frequencies, psd, fraction=1, f_min_hz=25.0, f_max_hz=706.0)
    np.testing.assert_allclose(np.diff(levels[:, 0]), 10.0 * np.log10(2.0), atol=1.0e-9)
    overall = st.overall_level(frequencies, psd, f_min_hz=1.0, f_max_hz=1024.0)
    assert overall[0] == pytest.approx(10.0 * np.log10(1.0e-6 * 1024.0 / 2.0e-5**2), rel=1.0e-9)

    assert st.sound_pressure_level(np.array(1.0)) == pytest.approx(93.9794000867, abs=1.0e-8)
    for frequency, level in [(10.0, -70.4), (100.0, -19.1), (1000.0, 0.0), (10000.0, -2.5), (20000.0, -9.3)]:
        assert st.a_weighting_db(np.array(frequency)) == pytest.approx(level, abs=0.12)


def test_the_overall_level_counts_every_bin_with_its_whole_width():
    n = 1024
    times = np.arange(n) / FS
    level = 10.0 * np.log10(2.0 / st.REFERENCE_PRESSURE_PA**2)
    # Tone on a middle bin
    frequencies, psd = st.periodogram(2.0 * np.sin(2.0 * np.pi * 100.0 * FS / n * times + 0.3), FS)
    assert st.overall_level(frequencies, psd) == pytest.approx(level, abs=1.0e-9)
    # Tone on the first bin, without a taper it has no leakage
    for phase in (0.0, 0.7, 0.5 * np.pi):
        frequencies, psd = st.periodogram(2.0 * np.sin(2.0 * np.pi * FS / n * times + phase), FS, window="rectangle")
        assert st.overall_level(frequencies, psd) == pytest.approx(level, abs=0.3)
    # White noise against its level from the time signal
    values = noise(32768)[:, 0]
    frequencies, psd, _ = st.welch(values, FS, segment_length=1024)
    assert st.overall_level(frequencies, psd) == pytest.approx(st.sound_pressure_level(np.var(values)), abs=0.1)


def test_the_report_reads_a_solver_output(tmp_path, capsys):
    times = np.arange(2048) / FS
    w = 2.0 * np.pi * 200.0
    source = write_source(
        tmp_path / "input.h5", [[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [1.0], times,
        {"p": np.sin(w * times)[:, None], "p_dot": w * np.cos(w * times)[:, None]},
    )
    run_solver(solver_config(source, tmp_path / "out.npz", receivers=[(2.0, 0.0, 0.0), (0.0, 2.0, 0.0)]), tmp_path)
    narrow, bands = tmp_path / "narrow.csv", tmp_path / "bands.csv"
    arguments = [str(tmp_path / "out.npz"), "--narrowband-csv", str(narrow), "--band-csv", str(bands), "--segment-steps", "512", "--a-weighting"]
    assert spectral_report(arguments) == 0
    out = capsys.readouterr().out
    assert "receiver 1: overall level" in out and "dB(A)" in out
    rows = np.loadtxt(narrow, delimiter=",", skiprows=1)
    peak = rows[np.argmax(rows[:, 1]), 0]
    assert abs(peak - 200.0) <= FS / 512
    assert "band_level_db_a_receiver_1" in bands.read_text()

    np.savez(tmp_path / "junk.npz", something=np.arange(4.0))
    with pytest.raises(SystemExit, match="No time array found"):
        spectral_report([str(tmp_path / "junk.npz")])


def test_the_report_uses_only_the_samples_inside_time_complete(tmp_path, capsys):
    times = np.arange(3000) / FS
    signals = np.vstack([2.0 * np.sin(2.0 * np.pi * 256.0 * times), 0.2 * np.sin(2.0 * np.pi * 512.0 * times)])
    ranges = np.array([[times[100], times[2499]], [times[300], times[2999]]])
    for name, value in (("clean", None), ("junk", 1.0e3)):
        if value is not None:
            signals[0, :100] = signals[0, 2500:] = signals[1, :300] = value
        np.savez(tmp_path / f"{name}.npz", time_vector=times, p_acou=signals, time_complete=ranges)
        assert spectral_report([str(tmp_path / f"{name}.npz"), "--band-csv", str(tmp_path / f"{name}.csv")]) == 0
    assert (tmp_path / "clean.csv").read_text() == (tmp_path / "junk.csv").read_text()
    assert "2400 complete samples of 3000 used per receiver" in capsys.readouterr().err

    np.savez(tmp_path / "empty.npz", time_vector=times, p_acou=signals, time_complete=np.array([np.nan, np.nan]))
    with pytest.raises(SystemExit, match="receiver 0 has no sample inside its time_complete range"):
        spectral_report([str(tmp_path / "empty.npz")])


@pytest.mark.parametrize("window", GUI_WINDOW_NAMES)
def test_the_gui_psd_is_the_averaged_tapered_periodogram(window):
    sample_rate = 8192.0
    t = np.arange(4096) / sample_rate
    x = 1.7 * np.sin(2.0 * np.pi * 256.0 * t + 0.3) + 0.4 * np.sin(2.0 * np.pi * 733.7 * t) + 2.5
    frequencies, psd = welch_psd(t, x, window=600, overlap=0.5, window_type=window)[:2]

    n = 512
    taper = np.ones(n) if window == "rectangle" else get_window(window, n)
    segments = [x[i:i + n] for i in range(0, x.size - n + 1, n // 2)]
    spectra = [np.abs(np.fft.rfft((s - s.mean()) * taper)) ** 2 / (sample_rate * np.sum(taper**2)) for s in segments]
    expected = np.mean(spectra, axis=0)
    expected[1:-1] *= 2.0
    np.testing.assert_allclose(frequencies, np.fft.rfftfreq(n, 1.0 / sample_rate))
    np.testing.assert_allclose(psd, expected, rtol=1.0e-10, atol=1.0e-14 * expected.max())


def test_the_gui_psd_needs_no_display():
    probe = "import sys, aconeko.scripts.psd_welch; assert 'tkinter' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", probe], env=command_env()).returncode == 0
