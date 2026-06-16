from __future__ import annotations

from pathlib import Path
from typing import Callable

import h5py
import numpy as np

Array = np.ndarray
EPS = 1.0e-300
DEN_EPS = 1.0e-12
REFERENCE_ATOL = 5.0e-6
REFERENCE_RTOL = 1.0e-4
ZERO_ATOL = 1.0e-14
CLOSURE_ATOL = 2.0e-12
CLOSURE_RTOL = 2.0e-11


def write_source_hdf5(
    filename: str | Path,
    points: Array,
    normals: Array,
    area: Array,
    tau: Array,
    p_values: Array,
    p_dot_values: Array,
) -> None:
    filename = Path(filename)
    points = np.asarray(points, dtype=float)
    normals = np.asarray(normals, dtype=float)
    area = np.asarray(area, dtype=float)
    tau = np.asarray(tau, dtype=float)
    p_values = np.asarray(p_values, dtype=float)
    p_dot_values = np.asarray(p_dot_values, dtype=float)

    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (n_source, 3)")
    if normals.shape != points.shape:
        raise ValueError("normals must have the same shape as points")
    if area.shape != (points.shape[0],):
        raise ValueError("area must have shape (n_source,)")
    if p_values.shape != (tau.size, points.shape[0]):
        raise ValueError("p_values must have shape (n_steps, n_source)")
    if p_dot_values.shape != p_values.shape:
        raise ValueError("p_dot_values must match p_values shape")

    if filename.exists():
        filename.unlink()

    dt_values = np.diff(tau)
    if dt_values.size == 0:
        raise ValueError("Need at least two source times")
    dt0 = float(dt_values[0])

    with h5py.File(filename, "w") as h5:
        static = h5.create_group("static")
        static.create_dataset("points", data=points)
        static.create_dataset("normals", data=normals)
        static.create_dataset("area", data=area)

        for i, time_value in enumerate(tau):
            group = h5.create_group(f"timestep_{i + 1}")
            group.attrs["time"] = float(time_value)
            group.attrs["DT"] = dt0 if i == 0 else float(tau[i] - tau[i - 1])
            group.create_dataset("p", data=p_values[i])
            group.create_dataset("p_dot", data=p_dot_values[i])


def load_point_npz(filename: str | Path) -> tuple[Array, Array, Array, Array]:
    data = np.load(filename)
    time_key = "time" if "time" in data else "time_vector"
    p_key = "p_acou" if "p_acou" in data else "aco_pressure"

    time = np.asarray(data[time_key], dtype=float).squeeze()
    p_acou = np.asarray(data[p_key], dtype=float).squeeze()
    p_loading = np.asarray(data["p_loading"], dtype=float).squeeze() if "p_loading" in data else p_acou.copy()
    p_thickness = np.asarray(data["p_thickness"], dtype=float).squeeze() if "p_thickness" in data else np.zeros_like(p_acou)
    return time, p_acou, p_loading, p_thickness


def relative_l2_error(numerical: Array, reference: Array) -> float:
    numerical = np.asarray(numerical, dtype=float)
    reference = np.asarray(reference, dtype=float)
    denom = float(np.linalg.norm(reference))
    if denom == 0.0:
        return float(np.linalg.norm(numerical - reference))
    return float(np.linalg.norm(numerical - reference) / denom)


def assert_close(name: str, numerical: Array, reference: Array, atol: float, rtol: float) -> None:
    numerical = np.asarray(numerical, dtype=float)
    reference = np.asarray(reference, dtype=float)
    max_abs = float(np.max(np.abs(numerical - reference))) if numerical.size else 0.0
    rel_l2 = relative_l2_error(numerical, reference)
    print(f"{name}: max_abs={max_abs:.6e}, rel_l2={rel_l2:.6e}")
    if max_abs > atol or rel_l2 > rtol:
        raise AssertionError(
            f"{name} failed: max_abs={max_abs:.6e} > {atol:.6e} "
            f"or rel_l2={rel_l2:.6e} > {rtol:.6e}"
        )


def safe_one_minus_mr(mr: Array) -> Array:
    den = 1.0 - np.asarray(mr, dtype=float)
    return np.where(np.abs(den) < DEN_EPS, np.sign(den + DEN_EPS) * DEN_EPS, den)


def unit_normals(normals: Array) -> Array:
    normals = np.asarray(normals, dtype=float)
    norm = np.linalg.norm(normals, axis=1)
    if np.any(norm <= 0.0):
        raise ValueError("normals must be non-zero")
    return normals / norm[:, None]


def continuous_curle_reference(
    times: Array,
    points: Array,
    normals: Array,
    area: Array,
    observer: Array,
    p_func: Callable[[int, Array], Array],
    p_dot_func: Callable[[int, Array], Array],
    c: float,
    density_scale: float = 1.0,
    velocity_scale: float = 1.0,
) -> Array:
    times = np.asarray(times, dtype=float)
    points = np.asarray(points, dtype=float)
    observer = np.asarray(observer, dtype=float)
    pressure_scale = density_scale * velocity_scale**2 / (4.0 * np.pi)
    normals_hat = unit_normals(normals)
    result = np.zeros_like(times, dtype=float)
    for s, point in enumerate(points):
        r_vec = observer - point
        r = max(float(np.linalg.norm(r_vec)), EPS)
        r_hat = r_vec / r
        cos_theta = float(np.dot(r_hat, normals_hat[s]))
        tau_emit = times - r / c
        p = p_func(s, tau_emit)
        p_dot = p_dot_func(s, tau_emit)
        result += ((p_dot / c) + (p / r)) * cos_theta / r * area[s]
    return pressure_scale * result


def rotation_matrix(axis: Array, angle: float) -> Array:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    kx, ky, kz = axis
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    v = 1.0 - c
    return np.array([
        [kx * kx * v + c,      kx * ky * v - kz * s, kx * kz * v + ky * s],
        [ky * kx * v + kz * s, ky * ky * v + c,      ky * kz * v - kx * s],
        [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
    ], dtype=float)



def load_yaml_config(filename: str | Path = "config.yml") -> dict:
    import yaml
    with open(filename, "r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def config_source_file(config: dict) -> str:
    return str(config["source"]["hdf5"]["source_file"])


def config_output_file(config: dict) -> str:
    return str(config["output"]["output_file"])


def config_sound_speed(config: dict) -> float:
    return float(config["acoustic_parameters"]["sound_speed"])


def config_density_scale(config: dict) -> float:
    return float(config["acoustic_parameters"].get("density_scale", 1.0))


def config_velocity_scale(config: dict) -> float:
    return float(config["acoustic_parameters"].get("velocity_scale", 1.0))


def config_point_observer(config: dict) -> Array:
    coords = config["receiver"]["point"]["receiver_coords"]
    if len(coords) != 1:
        raise ValueError("These point-regression comparison scripts expect exactly one receiver.")
    return np.asarray(coords[0], dtype=float)


def config_rotating_frame(config: dict) -> tuple[float, Array, Array, bool]:
    rotating = config.get("rotating_frame", {})
    omega = float(rotating.get("omega", 0.0))
    axis = np.asarray(rotating.get("rotation_axis", [0.0, 0.0, 1.0]), dtype=float)
    center = np.asarray(rotating.get("rotation_center", [0.0, 0.0, 0.0]), dtype=float)
    thickness_noise = bool(rotating.get("thickness_noise", False))
    return omega, axis, center, thickness_noise


def load_source_hdf5(filename: str | Path) -> tuple[Array, Array, Array, Array, Array, Array]:
    with h5py.File(filename, "r") as h5:
        points = h5["static/points"][:]
        normals = h5["static/normals"][:]
        area = h5["static/area"][:]
        steps = sorted(int(k.split("_")[1]) for k in h5 if k.startswith("timestep_"))
        tau = np.array([h5[f"timestep_{i}"].attrs["time"] for i in steps], dtype=float)
        p_values = np.array([h5[f"timestep_{i}/p"][:] for i in steps], dtype=float)
        p_dot_values = np.array([h5[f"timestep_{i}/p_dot"][:] for i in steps], dtype=float)
    return points, normals, area, tau, p_values, p_dot_values


def rotate_body_to_lab(vectors_body: Array, time_value: float, omega: float, axis: Array, center: Array | None = None) -> Array:
    rot = rotation_matrix(axis, float(omega) * float(time_value))
    vectors_body = np.asarray(vectors_body, dtype=float)
    if center is None:
        return vectors_body @ rot.T
    center = np.asarray(center, dtype=float)
    return center[None, :] + (vectors_body - center[None, :]) @ rot.T


def write_rotating_lab_geometry_hdf5(
    filename: str | Path,
    points_body: Array,
    normals_body: Array,
    area: Array,
    tau: Array,
    omega: float,
    axis: Array,
    center: Array,
) -> None:
    filename = Path(filename)
    if filename.exists():
        filename.unlink()

    points_body = np.asarray(points_body, dtype=float)
    normals_body = np.asarray(normals_body, dtype=float)
    area = np.asarray(area, dtype=float)
    tau = np.asarray(tau, dtype=float)
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    center = np.asarray(center, dtype=float)
    omega_vec = float(omega) * axis

    with h5py.File(filename, "w") as h5:
        static = h5.create_group("static")
        static.create_dataset("points_body", data=points_body)
        static.create_dataset("normals_body", data=normals_body)
        static.create_dataset("area", data=area)
        static.attrs["omega"] = float(omega)
        static.create_dataset("rotation_axis", data=axis)
        static.create_dataset("rotation_center", data=center)

        for i, time_value in enumerate(tau):
            points_lab = rotate_body_to_lab(points_body, float(time_value), omega, axis, center)
            normals_lab = rotate_body_to_lab(normals_body, float(time_value), omega, axis, center=None)
            rel_lab = points_lab - center[None, :]
            velocity_lab = np.cross(omega_vec[None, :], rel_lab)
            acceleration_lab = np.cross(omega_vec[None, :], velocity_lab)

            group = h5.create_group(f"timestep_{i + 1}")
            group.attrs["time"] = float(time_value)
            group.create_dataset("points", data=points_lab)
            group.create_dataset("normals", data=normals_lab)
            group.create_dataset("velocity", data=velocity_lab)
            group.create_dataset("acceleration", data=acceleration_lab)


def load_rotating_lab_geometry_hdf5(filename: str | Path) -> dict[str, Array]:
    with h5py.File(filename, "r") as h5:
        steps = sorted(int(k.split("_")[1]) for k in h5 if k.startswith("timestep_"))
        tau = np.array([h5[f"timestep_{i}"].attrs["time"] for i in steps], dtype=float)
        points = np.array([h5[f"timestep_{i}/points"][:] for i in steps], dtype=float)
        normals = np.array([h5[f"timestep_{i}/normals"][:] for i in steps], dtype=float)
        velocity = np.array([h5[f"timestep_{i}/velocity"][:] for i in steps], dtype=float)
        acceleration = np.array([h5[f"timestep_{i}/acceleration"][:] for i in steps], dtype=float)
        area = h5["static/area"][:]
    return {
        "tau": tau,
        "points": points,
        "normals": normals,
        "velocity": velocity,
        "acceleration": acceleration,
        "area": area,
    }


def fwh_lab_frame_integrands(
    points_lab: Array,
    normals_lab: Array,
    area: Array,
    velocity_lab: Array,
    acceleration_lab: Array,
    observer_lab: Array,
    p: Array,
    p_dot: Array,
    c: float,
    thickness_noise: bool,
) -> tuple[Array, Array, Array]:
    points_lab = np.asarray(points_lab, dtype=float)
    normals_hat = unit_normals(normals_lab)
    area = np.asarray(area, dtype=float)
    velocity_lab = np.asarray(velocity_lab, dtype=float)
    acceleration_lab = np.asarray(acceleration_lab, dtype=float)
    observer_lab = np.asarray(observer_lab, dtype=float)

    r_vec = observer_lab[None, :] - points_lab
    r = np.maximum(np.linalg.norm(r_vec, axis=1), EPS)
    r2 = r * r
    r_hat = r_vec / r[:, None]
    cos_theta = np.einsum("sj,sj->s", r_hat, normals_hat)

    mach = velocity_lab / c
    mach_dot = acceleration_lab / c
    mr = np.einsum("sj,sj->s", r_hat, mach)
    rhat_dot_mdot = np.einsum("sj,sj->s", r_hat, mach_dot)
    den1 = safe_one_minus_mr(mr)
    den2 = den1 * den1
    den3 = den2 * den1

    p = np.asarray(p, dtype=float)
    p_dot = np.asarray(p_dot, dtype=float)
    mn = np.einsum("sj,sj->s", mach, normals_hat)
    m2 = np.einsum("sj,sj->s", mach, mach)

    loading = (
        (p_dot * cos_theta) / (c * r * den2)
        + (rhat_dot_mdot * p * cos_theta) / (c * r * den3)
        + p * (cos_theta - mn) / (r2 * den2)
        + ((mr - m2) * p * cos_theta) / (r2 * den3)
    ) * area

    if thickness_noise:
        vn = np.einsum("sj,sj->s", velocity_lab, normals_hat)
        vdotn = np.zeros_like(vn)
        thickness = (
            vdotn / (r * den2)
            + (vn * rhat_dot_mdot) / (r * den3)
            + (c * vn * (mr - m2)) / (r2 * den3)
        ) * area
    else:
        thickness = np.zeros_like(loading)

    return loading, thickness, r


def _interpolate_over_global_tadv(values: Array, t_adv: Array, target_time: float) -> float:
    values = np.asarray(values, dtype=float)
    t_adv = np.asarray(t_adv, dtype=float)
    if target_time < min(t_adv[0], t_adv[-1]) or target_time > max(t_adv[0], t_adv[-1]):
        return 0.0

    if np.all(np.diff(t_adv) >= 0.0):
        order = None
        t_sorted = t_adv
        v_sorted = values
    else:
        order = np.argsort(t_adv)
        t_sorted = t_adv[order]
        v_sorted = values[order]

    idx = int(np.searchsorted(t_sorted, target_time, side="right") - 1)
    if idx < 0 or idx >= t_sorted.size - 1:
        return 0.0
    t0 = t_sorted[idx]
    t1 = t_sorted[idx + 1]
    if abs(t1 - t0) <= 1.0e-14:
        return float(v_sorted[idx])
    w = (target_time - t0) / (t1 - t0)
    return float((1.0 - w) * v_sorted[idx] + w * v_sorted[idx + 1])


def lab_frame_fwh_reference_global_search(
    target_times: Array,
    lab_geometry_file: str | Path,
    p_values: Array,
    p_dot_values: Array,
    observer: Array,
    c: float,
    thickness_noise: bool,
    density_scale: float = 1.0,
    velocity_scale: float = 1.0,
) -> tuple[Array, Array, Array]:
    data = load_rotating_lab_geometry_hdf5(lab_geometry_file)
    tau = data["tau"]
    points = data["points"]
    normals = data["normals"]
    velocity = data["velocity"]
    acceleration = data["acceleration"]
    area = data["area"]
    observer = np.asarray(observer, dtype=float)

    n_steps, n_source, _ = points.shape
    loading_samples = np.zeros((n_steps, n_source), dtype=float)
    thickness_samples = np.zeros((n_steps, n_source), dtype=float)
    t_adv_samples = np.zeros((n_steps, n_source), dtype=float)

    for j in range(n_steps):
        loading_j, thickness_j, r_j = fwh_lab_frame_integrands(
            points[j],
            normals[j],
            area,
            velocity[j],
            acceleration[j],
            observer,
            p_values[j],
            p_dot_values[j],
            c,
            thickness_noise,
        )
        loading_samples[j, :] = loading_j
        thickness_samples[j, :] = thickness_j
        t_adv_samples[j, :] = tau[j] + r_j / c

    pressure_scale = density_scale * velocity_scale**2 / (4.0 * np.pi)
    target_times = np.asarray(target_times, dtype=float)
    p_loading = np.zeros(target_times.size, dtype=float)
    p_thickness = np.zeros(target_times.size, dtype=float)

    for k, target in enumerate(target_times):
        for s in range(n_source):
            p_loading[k] += _interpolate_over_global_tadv(loading_samples[:, s], t_adv_samples[:, s], float(target))
            p_thickness[k] += _interpolate_over_global_tadv(thickness_samples[:, s], t_adv_samples[:, s], float(target))

    p_loading *= pressure_scale
    p_thickness *= pressure_scale
    return p_loading + p_thickness, p_loading, p_thickness
