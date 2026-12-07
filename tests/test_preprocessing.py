"""
Checks the low-pass filter and the time interpolation of the source preprocessing.
"""

import h5py
import numpy as np
import pytest
from scipy.signal import butter, filtfilt

from aconeko.config import ConfigLoader
from aconeko.data import SurfaceMetadata, SurfaceSet
from aconeko.mpi_utils import MpiContext
from aconeko.preprocessing import Hdf5Preprocessor
from aconeko.source_readers import read_hdf5_surface_set, write_hdf5_surface_set
from helpers import load_signals, run_solver, solver_config, write_config, write_source

N_SOURCE = 4
NAMES = ("p", "p_dot", "u", "u_dot", "rho", "rho_dot")


def series(times):
    """
    Source fields with a slow part and a 30 Hz part, u_dot is not the derivative of u.
    """

    t = np.asarray(times)[:, None]
    phase = np.linspace(0.0, 1.0, N_SOURCE)
    slow = np.sin(2.0 * np.pi * 2.0 * t + phase)
    fast = 0.2 * np.sin(2.0 * np.pi * 30.0 * t - phase)
    return {
        "p": slow + fast,
        "p_dot": np.cos(2.0 * np.pi * 3.0 * t + phase) + fast,
        "u": np.stack([slow, fast, slow * fast], axis=-1),
        "u_dot": np.stack([fast, slow, -slow], axis=-1),
        "rho": 1.3 + 0.04 * slow,
        "rho_dot": 0.08 * fast,
    }


def preprocess(tmp_path, times, model, names, **hdf5):
    fields = {name: values for name, values in series(times).items() if name in names}
    source = write_source(tmp_path / "input.h5", np.zeros((N_SOURCE, 3)), [[0.0, 0.0, 1.0]] * N_SOURCE, np.ones(N_SOURCE), times, fields)
    config = solver_config(source, tmp_path / "out.npz", model=model)
    config["source"]["hdf5"].update(hdf5)
    loaded = ConfigLoader.load(write_config(config, tmp_path / "case.yml"))
    processed = Hdf5Preprocessor(loaded, MpiContext(force_serial=True)).run_if_needed().source.hdf5.source_file
    assert processed == tmp_path / "processed_input.h5"
    with h5py.File(processed, "r") as h5:
        steps = range(1, len(times) + 1)
        assert all(set(h5[f"timestep_{i}"]) == set(names) for i in steps)
        return fields, {name: np.array([h5[f"timestep_{i}/{name}"][...] for i in steps]) for name in names}, h5


@pytest.mark.parametrize("model, names", [("curle", NAMES[:2]), ("fwh_permeable", NAMES)])
def test_the_low_pass_filter_is_a_zero_phase_butterworth_on_every_field(tmp_path, model, names):
    dt = 0.01
    times = np.arange(60) * dt
    original, filtered, _ = preprocess(
        tmp_path, times, model, names, filter={"enabled": True, "cutoff_frequency": 8.0, "order": 2},
    )
    b, a = butter(2, 8.0 / (0.5 / dt), btype="low")
    for name in names:
        np.testing.assert_allclose(filtered[name], filtfilt(b, a, original[name], axis=0), rtol=1.0e-13, atol=1.0e-13)


@pytest.mark.parametrize("model, names", [("curle", NAMES[:2]), ("fwh_permeable", NAMES[:4])])
def test_uneven_steps_are_interpolated_onto_even_ones(tmp_path, model, names):
    times = np.array([0.0, 0.07, 0.21, 0.33, 0.50])
    original, interpolated, _ = preprocess(tmp_path, times, model, names, time_interpolation={"enabled": True})
    uniform = np.linspace(times[0], times[-1], times.size)
    for name in names:
        flat = original[name].reshape(times.size, -1)
        expected = np.column_stack([np.interp(uniform, times, column) for column in flat.T])
        np.testing.assert_allclose(interpolated[name], expected.reshape(interpolated[name].shape), rtol=1.0e-14, atol=1.0e-14)
    with h5py.File(tmp_path / "processed_input.h5", "r") as h5:
        np.testing.assert_allclose(h5["tau"][...], uniform)
        np.testing.assert_allclose([h5[f"timestep_{i}"].attrs["time"] for i in range(1, 6)], uniform)


def test_the_processed_file_keeps_the_root_and_static_attributes(tmp_path):
    times = np.array([0.0, 0.07, 0.21, 0.33, 0.50])
    fields = {name: series(times)[name] for name in NAMES[:4]}
    source = write_source(
        tmp_path / "input.h5", np.zeros((N_SOURCE, 3)), [[0.0, 0.0, 1.0]] * N_SOURCE, np.ones(N_SOURCE), times, fields,
        attrs={"pressure_reference": 101325.0},
    )
    # Box with the four points of its two x faces
    surfaces = SurfaceSet(
        surfaces=(SurfaceMetadata(
            surface_id=0, surface_type="box", min_corner=(-1.0, -1.0, -1.0), max_corner=(1.0, 1.0, 1.0),
            n_cells=(1, 2, 1), open_faces=("y_min", "y_max", "z_min", "z_max"),
        ),),
        surface_offsets=(0, N_SOURCE),
    )
    with h5py.File(source, "r+") as h5:
        write_hdf5_surface_set(h5["static"], surfaces)
    config = solver_config(source, tmp_path / "out.npz", model="fwh_permeable")
    config["source"]["hdf5"]["time_interpolation"] = {"enabled": True}
    loaded = ConfigLoader.load(write_config(config, tmp_path / "case.yml"))
    processed = Hdf5Preprocessor(loaded, MpiContext(force_serial=True)).run_if_needed().source.hdf5.source_file
    with h5py.File(processed, "r") as h5:
        assert h5.attrs["pressure_reference"] == 101325.0
        assert h5.attrs["DT"] == pytest.approx(0.125)
        assert read_hdf5_surface_set(h5["static"]) == surfaces


def test_a_run_on_uneven_steps_uses_the_interpolated_file(tmp_path):
    times = np.sort(np.concatenate(([0.0, 0.4], np.random.default_rng(5).uniform(0.0, 0.4, 198))))
    w = 2.0 * np.pi * 5.0
    # Normal out of the fluid, the receiver lies on the fluid side
    source = write_source(
        tmp_path / "input.h5", [[0.0, 0.0, 0.0]], [[-1.0, 0.0, 0.0]], [1.0], times,
        {"p": np.sin(w * times)[:, None], "p_dot": w * np.cos(w * times)[:, None]},
    )
    config = solver_config(source, tmp_path / "out.npz")
    config["source"]["hdf5"]["time_interpolation"] = {"enabled": True}
    run_solver(config, tmp_path)
    time, p_acou, _, _ = load_signals(tmp_path / "out.npz")
    np.testing.assert_allclose(np.diff(time), 0.4 / 199, rtol=1.0e-9)
    reference = np.cos(w * (time - 2.0 / 343.0)) * w / (4.0 * np.pi * 2.0 * 343.0)
    reference += np.sin(w * (time - 2.0 / 343.0)) / (4.0 * np.pi * 4.0)
    assert np.max(np.abs(p_acou[0] - reference)) < 5.0e-2 * np.max(np.abs(reference))
