"""
Checks of the source data shared by the source readers and the preprocessing.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np


Array = np.ndarray


def validate_static_layout(file: h5py.File, source_file: str | Path):
    for name in ("static/points", "static/normals", "static/area"):
        if name not in file:
            raise KeyError(f"Source file '{source_file}' is missing /{name}.")

    points_shape = file["static/points"].shape
    normals_shape = file["static/normals"].shape
    area_shape = file["static/area"].shape

    if len(points_shape) != 2 or points_shape[1] != 3:
        raise ValueError("/static/points must have shape (n_source, 3).")
    if normals_shape != points_shape:
        raise ValueError("/static/normals must have the same shape as /static/points.")
    if len(area_shape) != 1 or area_shape[0] != points_shape[0]:
        raise ValueError("/static/area must have shape (n_source,).")


def validate_permeable_static_values(file: h5py.File):
    points = np.asarray(file["static/points"][...])
    normals = np.asarray(file["static/normals"][...])
    area = np.asarray(file["static/area"][...])

    if not _all_finite(points):
        raise ValueError("HDF5 static source: points contain non-finite values.")
    if not _all_finite(normals):
        raise ValueError("HDF5 static source: normals contain non-finite values.")
    if np.any(~np.any(normals != 0.0, axis=1)):
        raise ValueError("HDF5 static source: normals must be non-zero.")
    if not _all_finite(area):
        raise ValueError("HDF5 static source: area contains non-finite values.")
    if np.any(area <= 0.0):
        raise ValueError("HDF5 static source: area must be positive.")


def available_steps(file: h5py.File, source_file: str | Path):
    available = sorted(
        int(key.split("_", 1)[1])
        for key in file.keys()
        if key.startswith("timestep_") and key.split("_", 1)[1].isdigit()
    )
    if not available:
        raise ValueError(f"Source file '{source_file}' contains no timestep_i groups.")
    return available


def requested_steps(available: list[int], start: int, end: int, stride: int, source_file: str | Path):
    steps = list(range(int(start), int(end) + 1, int(stride)))
    available_set = set(available)
    missing = [step for step in steps if step not in available_set]
    if missing:
        raise KeyError(
            f"Source file '{Path(source_file).resolve()}' is missing requested "
            f"group '/timestep_{missing[0]}'."
        )
    return steps


def validate_curle_steps(
    file: h5py.File,
    steps: list[int],
    *,
    source_file: str | Path,
    require_fixed_dt: bool,
):
    n_source = int(file["static/points"].shape[0])
    for step in steps:
        group_name = f"timestep_{int(step)}"
        if group_name not in file:
            raise KeyError(
                f"Source file '{Path(source_file).resolve()}' is missing "
                f"/{group_name}."
            )
        _validate_curle_dynamic_group(file[group_name], group_name, n_source=n_source, source_file=source_file)
    times = [float(file[f"timestep_{int(step)}"].attrs["time"]) for step in steps]
    _validate_curle_time_series(steps, times, source_file=source_file, require_fixed_dt=require_fixed_dt)
    return times


def validate_permeable_steps(file: h5py.File, steps: list[int], *, fixed_dt: bool = True):
    n_source = int(file["static/points"].shape[0])
    density_present: bool | None = None
    times: list[float] = []
    dts: list[float] = []

    for step in steps:
        group_name = f"timestep_{step}"
        if group_name not in file:
            raise KeyError(f"Missing HDF5 group: {group_name}")
        present, time_value, dt_value = _validate_permeable_dynamic_group(
            file[group_name],
            group_name,
            n_source=n_source,
        )
        if density_present is None:
            density_present = present
        elif present != density_present:
            raise ValueError(
                "Permeable density datasets are not in every selected "
                "timestep, presence changes "
                f"at {group_name}."
            )
        times.append(time_value)
        dts.append(dt_value)

    _validate_permeable_time_series(steps, times, dts, fixed_dt=fixed_dt)
    return times


def validate_permeable_step_values(
    group_name: str,
    *,
    p: Array,
    p_dot: Array,
    u: Array,
    u_dot: Array,
    rho: Array | None = None,
    rho_dot: Array | None = None,
):
    """
    Checks that the arrays of a permeable step are finite and that rho is positive.
    """

    values_by_name = {
        "p": p,
        "p_dot": p_dot,
        "u": u,
        "u_dot": u_dot,
    }
    if rho is not None:
        values_by_name["rho"] = rho
    if rho_dot is not None:
        values_by_name["rho_dot"] = rho_dot

    check_finite(group_name, values_by_name)

    if rho is not None and np.any(np.asarray(rho) <= 0.0):
        raise ValueError(f"{group_name}: rho must be positive.")


def finite_scalar_attribute(value, message: str):
    array = np.asarray(value)
    if (
        array.shape != ()
        or not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise ValueError(message)
    try:
        scalar = float(array)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(scalar):
        raise ValueError(message)
    return scalar


def check_finite(label: str, values_by_name: dict[str, Array]):
    for name, values in values_by_name.items():
        if not _all_finite(values):
            raise ValueError(f"{label}: {name} contains non-finite values.")


def _validate_curle_dynamic_group(
    group: h5py.Group,
    group_name: str,
    *,
    n_source: int,
    source_file: str | Path,
):
    """
    Checks one Curle step, p and p_dot of shape (n_source,) with finite values and a finite time.
    """

    source_path = Path(source_file).resolve()
    group_path = f"/{group_name}"
    for name in ("p", "p_dot"):
        dataset_path = f"{group_path}/{name}"
        if name not in group:
            raise KeyError(
                f"Source file '{source_path}' is missing dataset "
                f"'{dataset_path}'."
            )
        actual_shape = tuple(group[name].shape)
        expected_shape = (int(n_source),)
        if actual_shape != expected_shape:
            raise ValueError(
                f"Source file '{source_path}' dataset '{dataset_path}' must "
                f"have shape {expected_shape}, got {actual_shape}."
            )
        values = np.asarray(group[name][...])
        if not _all_finite(values):
            raise ValueError(
                f"Source file '{source_path}' dataset '{dataset_path}' "
                "contains non-finite values."
            )

    attribute_path = f"{group_path}@time"
    if "time" not in group.attrs:
        raise KeyError(
            f"Source file '{source_path}' is missing attribute "
            f"'{attribute_path}'."
        )
    finite_scalar_attribute(
        group.attrs["time"],
        f"Source file '{source_path}' attribute '{attribute_path}' must be finite.",
    )


def _validate_curle_time_series(
    steps: list[int],
    times: list[float],
    *,
    source_file: str | Path,
    require_fixed_dt: bool,
) -> None:
    """
    Checks that the times of the Curle steps increase.
    With require_fixed_dt the step must also be fixed.
    """

    if len(times) < 2:
        return
    source_path = Path(source_file).resolve()
    tau = np.asarray(times, dtype=float)
    increments = np.diff(tau)
    invalid = np.flatnonzero(~np.isfinite(increments) | (increments <= 0.0))
    if invalid.size:
        step = int(steps[int(invalid[0]) + 1])
        raise ValueError(
            f"Source file '{source_path}' attribute '/timestep_{step}@time' "
            "must be finite and greater than the previous "
            "time."
        )
    if require_fixed_dt and not np.allclose(
        increments, np.mean(increments), rtol=1.0e-8, atol=1.0e-12
    ):
        raise ValueError(
            f"Source file '{source_path}' selected timestep time attributes "
            "must have fixed cadence unless "
            "source.hdf5.time_interpolation.enabled=true, "
            f"min(dt)={float(np.min(increments)):.16e}, "
            f"max(dt)={float(np.max(increments)):.16e}."
        )


def _validate_permeable_dynamic_group(
    group: h5py.Group,
    group_name: str,
    *,
    n_source: int,
):
    for name in ("p", "p_dot", "u", "u_dot"):
        if name not in group:
            raise KeyError(f"{group_name} is missing dataset '{name}'.")
    if "time" not in group.attrs:
        raise KeyError(f"{group_name} is missing attribute 'time'.")

    has_rho = "rho" in group
    has_rho_dot = "rho_dot" in group
    if has_rho and not has_rho_dot:
        raise KeyError(
            f"{group_name} is missing dataset 'rho_dot' required when 'rho' is present."
        )
    if has_rho_dot and not has_rho:
        raise ValueError(
            f"{group_name} has dataset 'rho_dot' but no 'rho'. Provide both or neither."
        )

    expected_shapes = {
        "p": ((n_source,), "(n_source,)"),
        "p_dot": ((n_source,), "(n_source,)"),
        "u": ((n_source, 3), "(n_source, 3)"),
        "u_dot": ((n_source, 3), "(n_source, 3)"),
    }
    if has_rho:
        expected_shapes["rho"] = ((n_source,), "(n_source,)")
        expected_shapes["rho_dot"] = ((n_source,), "(n_source,)")

    for name, (expected_shape, expected_text) in expected_shapes.items():
        actual_shape = tuple(group[name].shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"{group_name}: {name} must have shape {expected_text}, got {actual_shape}."
            )

    for name in ("u", "u_dot", "rho", "rho_dot"):
        if name in group and np.dtype(group[name].dtype).name != "float64":
            raise ValueError(
                f"{group_name}: {name} must have dtype float64, got {group[name].dtype}."
            )

    if "DT" not in group.attrs:
        raise KeyError(f"{group_name} is missing attribute 'DT'.")

    time_value = finite_scalar_attribute(
        group.attrs["time"],
        f"{group_name}: attribute 'time' must be finite.",
    )
    dt_value = finite_scalar_attribute(
        group.attrs["DT"],
        f"{group_name}: attribute 'DT' must be finite and positive.",
    )
    if dt_value <= 0.0:
        raise ValueError(f"{group_name}: attribute 'DT' must be finite and positive.")

    return has_rho, time_value, dt_value


def _validate_permeable_time_series(
    steps: list[int],
    times: list[float],
    dts: list[float],
    *,
    fixed_dt: bool,
):
    if len(times) < 2:
        return

    tau = np.asarray(times, dtype=float)
    increments = np.diff(tau)
    if np.any(increments <= 0.0):
        raise ValueError("Source time vector must be strictly increasing.")
    if not fixed_dt:
        return

    mean_dt = float(np.mean(increments))
    if not np.allclose(increments, mean_dt, rtol=1.0e-8, atol=1.0e-12):
        raise ValueError(
            "Source time vector is not fixed-dt within tolerance. "
            f"min(dt)={float(np.min(increments)):.16e}, "
            f"max(dt)={float(np.max(increments)):.16e}, mean(dt)={mean_dt:.16e}."
        )

    expected_by_step = np.concatenate((increments[:1], increments))
    for step, dt_value, source_increment in zip(steps, dts, expected_by_step):
        if not np.isclose(dt_value, source_increment, rtol=1.0e-8, atol=1.0e-12):
            raise ValueError(
                f"timestep_{step}: attribute 'DT'={dt_value:.16e} does not match "
                f"the source-time increment {source_increment:.16e} within "
                "fixed-dt tolerance."
            )


def _all_finite(values):
    try:
        return bool(np.all(np.isfinite(values)))
    except TypeError:
        return False
