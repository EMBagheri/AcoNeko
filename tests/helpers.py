"""
Helper functions of the tests for source files, solver runs and commands.
"""

import functools
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

SRC = Path(__file__).resolve().parents[1] / "src"

# Job variables of an MPI launch, refused by a nested mpiexec
LAUNCH_VARIABLES = ("OMPI_COMM_WORLD_", "OMPI_UNIVERSE_SIZE", "OMPI_MCA_ess", "OMPI_MCA_orte_")
PARTNER_TIMEOUT = 30.0


def write_source(path, points, normals, area, times, fields, attrs=None, dt=None):
    """
    Writes a source file with the /static group and one /timestep_<i> group per time.

    Parameters
    ----------
    fields : dict
        Datasets of each timestep (p, p_dot, u, u_dot, rho, rho_dot), time on the first axis.
    attrs : dict, optional
        Attributes of the file root.
    dt : float, optional
        DT attribute of every timestep (default is the difference of adjacent times).
    """

    times = np.asarray(times, dtype=float)
    with h5py.File(path, "w") as h5:
        for name, value in (attrs or {}).items():
            h5.attrs[name] = value
        static = h5.create_group("static")
        static.create_dataset("points", data=np.asarray(points, dtype=float))
        static.create_dataset("normals", data=np.asarray(normals, dtype=float))
        static.create_dataset("area", data=np.asarray(area, dtype=float))
        for index, time_value in enumerate(times):
            group = h5.create_group(f"timestep_{index + 1}")
            group.attrs["time"] = float(time_value)
            group.attrs["DT"] = float(dt or times[max(index, 1)] - times[max(index, 1) - 1])
            for name, values in fields.items():
                group.create_dataset(name, data=np.asarray(values[index], dtype=float))
    return Path(path)


def solver_config(source_file, output_file, receivers=((2.0, 0.0, 0.0),), model="curle"):
    """
    Returns a minimal offline configuration with point receivers and NPZ output.
    """

    return {
        "simulation": {"run_mode": "offline"},
        "source": {"mode": "hdf5_batch", "hdf5": {"source_file": str(source_file)}},
        "acoustic_parameters": {"sound_speed": 343.0},
        "acoustic_analogy": {"model": model},
        "receiver": {"type": "point", "point": {"receiver_coords": [list(r) for r in receivers]}},
        "output": {"format": "npz", "output_file": str(output_file), "write_xdmf": False},
        "display": {"show_progress": False},
    }


def write_config(config, path):
    Path(path).write_text(yaml.safe_dump(config), encoding="utf-8")
    return Path(path)


def run_solver(config, directory, name="case"):
    """
    Writes the configuration to a YAML file and runs the solver on it in this process.
    """

    from aconeko.config import ConfigLoader
    from aconeko.pipeline import AcousticPipelineFactory

    path = write_config(config, Path(directory) / f"{name}.yml")
    AcousticPipelineFactory(ConfigLoader.load(path)).create_processor().run()
    return path


def load_signals(path):
    """
    Returns time_vector, p_acou, p_loading and p_thickness of an NPZ output file.
    """

    with np.load(path) as data:
        return tuple(np.asarray(data[key]) for key in ("time_vector", "p_acou", "p_loading", "p_thickness"))


def command_env():
    env = {name: value for name, value in os.environ.items() if not name.startswith(LAUNCH_VARIABLES)}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(SRC), env.get("PYTHONPATH"))))
    env.setdefault("MPLBACKEND", "Agg")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run_command(arguments, cwd, timeout=180):
    """
    Runs a command and fails the test with its output if the return code is not zero.
    """

    result = subprocess.run(
        [str(a) for a in arguments], cwd=cwd, env=command_env(),
        capture_output=True, text=True, timeout=timeout,
    )
    assert result.returncode == 0, f"{arguments}\n{result.stdout}\n{result.stderr}"
    return result


def python_module(module, *arguments):
    return [sys.executable, "-m", module, *[str(a) for a in arguments]]


def mpiexec(ranks):
    """
    Returns the mpiexec or mpirun command for a number of ranks.
    """

    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    if launcher is None:
        pytest.fail("mpiexec not found: mpi4py needs an MPI installation with its launcher")
    version = subprocess.run([launcher, "--version"], capture_output=True, text=True).stdout
    extra = ["--oversubscribe"] if "Open MPI" in version or "OpenRTE" in version else []
    return [launcher, "-n", str(ranks), *extra]


@functools.lru_cache(maxsize=None)
def _importable(module):
    probe = [sys.executable, "-c", f"import {module}"]
    return subprocess.run(probe, env=command_env(), capture_output=True).returncode == 0


def require_adios2():
    if not _importable("adios2.bindings"):
        pytest.skip("needs the optional ADIOS2 Python bindings")


@functools.lru_cache(maxsize=None)
def _adios2_with_mpi():
    probe = [sys.executable, "-c", "import adios2.bindings as a; raise SystemExit(not a.is_built_with_mpi)"]
    return subprocess.run(probe, env=command_env(), capture_output=True).returncode == 0


def require_adios2_mpi():

    require_adios2()
    if not _adios2_with_mpi():
        pytest.skip("needs ADIOS2 built with MPI for two ranks on one stream")


def require_pysemtools():
    """
    Skips the test if pySEMTools is not installed.
    """

    if not _importable("pysemtools.interpolation.probes"):
        pytest.skip("needs pySEMTools for spectral element sources")


def run_pair(consumer, producer, cwd, timeout=180, stop_producer=False):
    """
    Runs a stream reader and a stream writer in one folder and returns their logs.

    With stop_producer only the reader has to finish.
    """

    processes = []
    logs = [Path(cwd) / "consumer.log", Path(cwd) / "producer.log"]
    problem = None
    try:
        for command, log in zip((consumer, producer), logs):
            with log.open("w") as handle:
                processes.append(subprocess.Popen(
                    [str(a) for a in command], cwd=cwd, env=command_env(),
                    stdout=handle, stderr=subprocess.STDOUT,
                ))
        needed = processes[: 1 if stop_producer else 2]
        start, first_end = time.monotonic(), None
        while True:
            codes = [process.poll() for process in needed]
            if None not in codes or any(code not in (None, 0) for code in codes):
                break
            now = time.monotonic()
            if first_end is None and 0 in codes:
                first_end = now
            if first_end is not None and now - first_end > PARTNER_TIMEOUT:
                problem = f"partner still running {PARTNER_TIMEOUT:g} s after the other process ended"
                break
            if now - start > timeout:
                problem = f"stream not finished after {timeout:g} s"
                break
            time.sleep(0.1)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    text = "\n".join(f"--- {log.name}\n{log.read_text()}" for log in logs)
    codes = [process.returncode for process in needed]
    assert problem is None and set(codes) == {0}, f"{problem or 'a process failed'}, return codes {codes}\n{text}"
    return text
