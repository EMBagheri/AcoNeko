"""
Checks the NPZ and HDF5 output files, parallel HDF5 and the output of reruns and failed runs.
"""

from dataclasses import replace

import h5py
import numpy as np
import pytest

from aconeko.config import ConfigLoader
from aconeko.mpi_utils import MpiContext
from aconeko.source_readers import Hdf5BatchSourceReader
from aconeko.writers import Hdf5MicArrayWriter, NpzSignalWriter, ParallelHdf5MicArrayWriter
from helpers import load_signals, mpiexec, python_module, run_command, run_solver, solver_config, write_config, write_source

N_STEPS = 40


@pytest.fixture
def source(tmp_path):
    rng = np.random.default_rng(1234)
    normals = rng.normal(size=(5, 3))
    times = np.arange(N_STEPS) * 2.0e-3
    phase = rng.uniform(0.0, 2.0 * np.pi, 5)
    w = 2.0 * np.pi * 25.0
    fields = {"p": np.sin(w * times[:, None] + phase), "p_dot": w * np.cos(w * times[:, None] + phase)}
    return write_source(tmp_path / "input.h5", rng.uniform(-0.1, 0.1, (5, 3)), normals, rng.uniform(0.5, 1.5, 5), times, fields)


def mic_array(source, output, **output_options):
    config = solver_config(source, output)
    config["acoustic_parameters"]["sound_speed"] = 10.0
    config["receiver"] = {
        "type": "mic_array", "method": "from_corners",
        "from_corners": {"corner_1": [-0.5, -0.5, 0.4], "corner_2": [0.5, 0.5, 0.4], "n_1": 4, "n_2": 3},
    }
    config["output"] = {"output_file": str(output), "write_xdmf": False, **output_options}
    return config


def read_mic_array(path):
    with h5py.File(path, "r") as h5:
        steps = sorted((k for k in h5 if k.startswith("timestep_")), key=lambda k: int(k.split("_")[1]))
        return {k: (h5[k]["p_acou"][...], h5[k].attrs["time"]) for k in steps}, h5["static/points"][...]


def test_npz_signals_have_one_row_per_receiver(tmp_path, source):
    receivers = [(1.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 3.0)]
    run_solver(solver_config(source, tmp_path / "out.npz", receivers), tmp_path)
    with np.load(tmp_path / "out.npz") as data:
        assert set(data.files) == {"time_vector", "p_acou", "p_loading", "p_thickness", "time_complete"}
        n_times = data["time_vector"].size
        assert n_times > N_STEPS // 2
        for key in ("p_acou", "p_loading", "p_thickness"):
            assert data[key].shape == (3, n_times) and data[key].dtype == np.float64
        assert np.all(np.diff(data["time_vector"]) > 0.0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["case.yml", "input.h5", "out.npz"]


@pytest.mark.parametrize("output_format", ["npz", "hdf5"])
def test_the_flush_interval_does_not_change_the_result(tmp_path, source, output_format):
    results = []
    for interval in (1, 1000):
        output = tmp_path / f"flush_{interval}.{output_format}"
        if output_format == "npz":
            config = solver_config(source, output, receivers=[(0.5, 0.1, 0.0), (-0.3, 0.4, 0.2)])
            config["acoustic_parameters"]["sound_speed"] = 10.0
        else:
            config = mic_array(source, output)
        config["output"]["update"] = {"flush_interval_steps": interval}
        run_solver(config, tmp_path, f"flush_{interval}")
        results.append(load_signals(output)[1] if output_format == "npz" else read_mic_array(output)[0])
    if output_format == "npz":
        np.testing.assert_array_equal(results[0], results[1])
    else:
        assert results[0].keys() == results[1].keys() and len(results[0]) > 0
        for key, (values, _) in results[0].items():
            np.testing.assert_array_equal(values, results[1][key][0])


def test_hdf5_microphone_arrays_store_points_topology_and_one_group_per_time(tmp_path, source):
    run_solver(mic_array(source, tmp_path / "f8.h5", hdf5_dtype="float64"), tmp_path, "f8")
    run_solver(mic_array(source, tmp_path / "f4.h5"), tmp_path, "f4")
    double, points = read_mic_array(tmp_path / "f8.h5")
    single, _ = read_mic_array(tmp_path / "f4.h5")
    assert points.shape == (12, 3)
    with h5py.File(tmp_path / "f8.h5", "r") as h5:
        assert h5["static/topology"].shape == (6, 4)
    times = [time for _, time in double.values()]
    assert np.all(np.diff(times) > 0.0)
    for key, (values, _) in double.items():
        assert values.dtype == np.float64 and single[key][0].dtype == np.float32
        np.testing.assert_allclose(single[key][0], values.astype(np.float32), rtol=1.0e-6, atol=1.0e-9)


def test_reruns_replace_npz_and_archive_hdf5_and_a_failed_run_publishes_nothing(tmp_path, source, monkeypatch):
    npz = solver_config(source, tmp_path / "out.npz")
    run_solver(npz, tmp_path, "npz")
    first = load_signals(tmp_path / "out.npz")
    hdf5 = mic_array(source, tmp_path / "out.h5", write_xdmf=True)
    for _ in range(2):
        run_solver(npz, tmp_path, "npz")
        run_solver(hdf5, tmp_path, "hdf5")
    assert not (tmp_path / "out_1.npz").exists()
    assert (tmp_path / "out_1.h5").is_file() and not (tmp_path / "out_2.h5").exists()
    kept = (tmp_path / "out_1.xdmf").read_text()
    assert ">out_1.h5:/" in kept and ">out.h5:/" not in kept
    assert ">out.h5:/" in (tmp_path / "out.xdmf").read_text()

    read_step = Hdf5BatchSourceReader.read_step

    def failing_read(self, handle, layout):
        if handle.step_index == N_STEPS // 2:
            raise RuntimeError("disk failure")
        return read_step(self, handle, layout)

    monkeypatch.setattr(Hdf5BatchSourceReader, "read_step", failing_read)
    before = sorted(p.name for p in tmp_path.iterdir())
    for config, name in ((npz, "npz"), (hdf5, "hdf5")):
        with pytest.raises(RuntimeError, match="disk failure"):
            run_solver(config, tmp_path, name)
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    for ours, theirs in zip(load_signals(tmp_path / "out.npz"), first):
        np.testing.assert_array_equal(ours, theirs)


def test_a_print_rank_outside_the_ranks_stops_the_run_before_any_output(tmp_path, source):
    config = solver_config(source, tmp_path / "out.npz")
    config["display"]["print_rank"] = 1
    with pytest.raises(ValueError, match="display.print_rank must be between 0 and 0, got 1"):
        run_solver(config, tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["case.yml", "input.h5"]


def test_writers_for_other_output_files_keep_their_kind_and_settings(tmp_path, source):
    config = ConfigLoader.load(write_config(mic_array(source, tmp_path / "out.h5", hdf5_dtype="float64"), tmp_path / "case.yml"))
    mpi_context = MpiContext(force_serial=True)
    writers = (NpzSignalWriter(config), Hdf5MicArrayWriter(config), ParallelHdf5MicArrayWriter(config, mpi_context=mpi_context))
    assert [(w.writes_on_all_ranks, w.stores_noise_terms) for w in writers] == [(False, True), (False, False), (True, False)]
    for writer in writers:
        other = writer.for_surface(3)
        assert type(other) is type(writer) and other.mpi_context is writer.mpi_context and writer.config is config
        assert other.config.output == replace(config.output, output_file=tmp_path / "out_surface_3.h5")
        assert other.config.acoustic_parameters is config.acoustic_parameters


def test_parallel_hdf5_on_two_ranks_gives_the_serial_file(tmp_path, source):
    if not h5py.get_config().mpi:
        pytest.skip("needs h5py built with MPI")
    run_solver(mic_array(source, tmp_path / "serial.h5"), tmp_path, "serial")
    for decomposition in ("source", "receiver"):
        config = mic_array(source, tmp_path / f"{decomposition}.h5", write_xdmf=True)
        config["parallel"] = {"decomposition": decomposition, "parallel_io": True}
        path = write_config(config, tmp_path / f"{decomposition}.yml")
        run_command(mpiexec(2) + python_module("aconeko.run_aconeko", path), tmp_path)

        serial, serial_points = read_mic_array(tmp_path / "serial.h5")
        parallel, points = read_mic_array(tmp_path / f"{decomposition}.h5")
        np.testing.assert_array_equal(points, serial_points)
        assert parallel.keys() == serial.keys()
        for key, (values, time) in serial.items():
            assert parallel[key][1] == pytest.approx(time, abs=1.0e-15)
            np.testing.assert_allclose(parallel[key][0], values, rtol=1.0e-6, atol=1.0e-12)
        assert (tmp_path / f"{decomposition}.xdmf").is_file()
