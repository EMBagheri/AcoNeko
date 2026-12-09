"""
Writes the analytic field of a monopole on sphere and box surfaces to an ADIOS2 SST stream.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np

from aconeko.data import SourceGeometry, SurfaceMetadata, SurfaceSet


# Box faces x_min to z_max, bit i set for an open face i
BOX_FACE_ORDER = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")

DEFAULT_FREQUENCY = 100.0
DEFAULT_Q0 = 1.0 / 3000.0
DEFAULT_RHO0 = 1.2
DEFAULT_SOUND_SPEED = 343.0
DEFAULT_DT = 2.5e-5
DEFAULT_STEPS = 1601
DEFAULT_START_TIME = -0.005


@dataclass(frozen=True)
class MonopoleFields:
    """
    Fields of the monopole at one source time.
    """

    p: np.ndarray
    p_dot: np.ndarray
    u: np.ndarray
    u_dot: np.ndarray
    rho: np.ndarray | None
    rho_dot: np.ndarray | None


def _is_integer(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _vector3(value: Any, label: str) -> tuple[float, float, float]:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain exactly three finite numbers") from exc
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain exactly three finite numbers")
    return tuple(float(component) for component in array)


def _surface_id(value: Any, label: str) -> int:
    if not _is_integer(value) or not 0 <= int(value) <= np.iinfo(np.int32).max:
        raise ValueError(f"{label}.surface_id must be a nonnegative int32")
    return int(value)


def load_surface_spec(value: str | Path | Mapping[str, Any]) -> SurfaceSet:
    """
    Parses the surfaces JSON with the keys sphere and boxes.
    """

    if isinstance(value, Mapping):
        raw: Any = dict(value)
    else:
        text = str(value).strip()
        if text.startswith("{"):
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"--surfaces inline JSON is invalid: {exc}") from exc
        else:
            path = Path(text)
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError as exc:
                raise ValueError(f"--surfaces file not found: {path}") from exc
            except json.JSONDecodeError as exc:
                raise ValueError(f"--surfaces file '{path}' is invalid JSON: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError("--surfaces must describe a JSON object")
    unknown = sorted(set(raw) - {"sphere", "boxes"})
    if unknown:
        raise ValueError(f"--surfaces contains unknown key(s): {unknown}")

    surfaces: list[SurfaceMetadata] = []
    # Sphere: surface_id, center, radius and at least 32 points
    sphere = raw.get("sphere")
    if sphere is not None:
        if not isinstance(sphere, dict):
            raise ValueError("surfaces.sphere must be an object or null")
        required = {"surface_id", "center", "radius", "n_points"}
        missing = sorted(required - set(sphere))
        if missing:
            raise ValueError(f"surfaces.sphere is missing required key(s): {missing}")
        if "open_faces" in sphere:
            raise ValueError("sphere.open_faces is unsupported, spheres remain closed")
        unknown = sorted(set(sphere) - required)
        if unknown:
            raise ValueError(f"surfaces.sphere contains unknown key(s): {unknown}")
        surface_id = _surface_id(sphere["surface_id"], "sphere")
        n_points = sphere["n_points"]
        if not _is_integer(n_points) or int(n_points) < 32:
            raise ValueError("sphere.n_points must be an integer >= 32")
        try:
            radius = float(sphere["radius"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("sphere.radius must be finite and positive") from exc
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("sphere.radius must be finite and positive")
        surfaces.append(SurfaceMetadata(
            surface_id=surface_id, surface_type="sphere", center=_vector3(sphere["center"], "sphere.center"),
            radius=radius, n_points=int(n_points),
        ))

    # Boxes: min_corner, max_corner, n_cells and open_faces
    boxes = raw.get("boxes")
    if boxes is None:
        boxes = []
    if not isinstance(boxes, list):
        raise ValueError("surfaces.boxes must be a list")
    if len(boxes) > 3:
        raise ValueError("surfaces.boxes may contain at most three boxes")
    for index, box in enumerate(boxes):
        label = f"boxes[{index}]"
        if not isinstance(box, dict):
            raise ValueError(f"{label} must be an object")
        required = {"surface_id", "min_corner", "max_corner", "n_cells"}
        missing = sorted(required - set(box))
        if missing:
            raise ValueError(f"{label} is missing required key(s): {missing}")
        unknown = sorted(set(box) - required - {"open_faces"})
        if unknown:
            raise ValueError(f"{label} contains unknown key(s): {unknown}")
        surface_id = _surface_id(box["surface_id"], label)
        minimum = _vector3(box["min_corner"], f"{label}.min_corner")
        maximum = _vector3(box["max_corner"], f"{label}.max_corner")
        if np.any(np.asarray(minimum) >= np.asarray(maximum)):
            raise ValueError(f"{label}.min_corner must be strictly below max_corner")
        cells = box["n_cells"]
        if (
            not isinstance(cells, (list, tuple))
            or len(cells) != 3
            or any(not _is_integer(component) or int(component) < 1 for component in cells)
        ):
            raise ValueError(f"{label}.n_cells must contain exactly three positive integers")
        open_faces = box.get("open_faces", [])
        if (
            not isinstance(open_faces, (list, tuple))
            or any(not isinstance(face, str) for face in open_faces)
            or len(set(open_faces)) != len(open_faces)
            or any(face not in BOX_FACE_ORDER for face in open_faces)
        ):
            raise ValueError(f"{label}.open_faces must contain unique names from {list(BOX_FACE_ORDER)}")
        if len(open_faces) == len(BOX_FACE_ORDER):
            raise ValueError(f"{label}.open_faces must keep at least one face")
        surfaces.append(SurfaceMetadata(
            surface_id=surface_id, surface_type="box", min_corner=minimum, max_corner=maximum,
            n_cells=tuple(int(component) for component in cells), open_faces=tuple(open_faces),
        ))

    if not surfaces:
        raise ValueError("--surfaces must contain a sphere and/or at least one box")
    surfaces.sort(key=lambda surface: surface.surface_id)
    offsets = np.cumsum([0] + [surface.point_count for surface in surfaces])
    return SurfaceSet(surfaces=tuple(surfaces), surface_offsets=tuple(int(offset) for offset in offsets))


def equal_area_zonal_sphere(surface: SurfaceMetadata) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Points of equal area on latitude bands of the sphere.
    """

    center = np.asarray(surface.center, dtype=np.float64)
    radius = float(surface.radius)
    n_points = int(surface.n_points)

    # n_bands of width dtheta, close to the mean point spacing
    target_dtheta = math.sqrt(4.0 * math.pi / n_points)
    n_bands = max(1, int(math.floor(math.pi / target_dtheta + 0.5)))
    dtheta = math.pi / n_bands
    boundaries = np.arange(n_bands + 1, dtype=np.float64) * dtheta
    band_area = 2.0 * math.pi * radius**2 * (np.cos(boundaries[:-1]) - np.cos(boundaries[1:]))
    # Points per band in proportion to its area, largest remainders first
    ideal_counts = n_points * band_area / (4.0 * math.pi * radius**2)
    band_counts = np.floor(ideal_counts).astype(np.int64)
    deficit = n_points - int(np.sum(band_counts))
    fractional = ideal_counts - band_counts
    order = sorted(range(n_bands), key=lambda index: (-float(fractional[index]), index))
    for index in order[:deficit]:
        band_counts[index] += 1

    points, normals, area = [], [], []
    for band_index, count_value in enumerate(band_counts):
        count = int(count_value)
        theta = (band_index + 0.5) * dtheta
        dphi = 2.0 * math.pi / count
        # Shift phi by half a spacing on every other band
        phi0 = 0.5 * dphi * ((band_index + 1) % 2)
        phi = phi0 + np.arange(count, dtype=np.float64) * dphi
        sin_theta = math.sin(theta)
        band_normals = np.column_stack(
            (sin_theta * np.cos(phi), sin_theta * np.sin(phi), np.full(count, math.cos(theta), dtype=np.float64))
        )
        normals.append(band_normals)
        points.append(center[None, :] + radius * band_normals)
        area.append(np.full(count, float(band_area[band_index]) / count))
    return np.concatenate(points), np.concatenate(normals), np.concatenate(area)


def midpoint_box(surface: SurfaceMetadata) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cell midpoints on the closed faces of a box, face by face from x_min to z_max.
    """

    minimum = np.asarray(surface.min_corner, dtype=np.float64)
    maximum = np.asarray(surface.max_corner, dtype=np.float64)
    nx, ny, nz = surface.n_cells
    # spacing: box length over n_cells in x, y and z
    spacing = (maximum - minimum) / np.asarray((nx, ny, nz), dtype=np.float64)
    points, normals, area = [], [], []
    faces = (
        ("x_min", 0, -1, 1, 2, ny, nz),
        ("x_max", 0, +1, 1, 2, ny, nz),
        ("y_min", 1, -1, 0, 2, nx, nz),
        ("y_max", 1, +1, 0, 2, nx, nz),
        ("z_min", 2, -1, 0, 1, nx, ny),
        ("z_max", 2, +1, 0, 1, nx, ny),
    )
    for face, axis, side, outer_axis, inner_axis, n_outer, n_inner in faces:
        if face in surface.open_faces:
            continue
        for outer in range(n_outer):
            for inner in range(n_inner):
                point = minimum.copy()
                point[axis] = minimum[axis] if side < 0 else maximum[axis]
                point[outer_axis] += (outer + 0.5) * spacing[outer_axis]
                point[inner_axis] += (inner + 0.5) * spacing[inner_axis]
                normal = np.zeros(3, dtype=np.float64)
                normal[axis] = float(side)
                points.append(point)
                normals.append(normal)
                area.append(spacing[outer_axis] * spacing[inner_axis])
    return np.array(points), np.array(normals), np.array(area, dtype=np.float64)


def build_surface_geometry(surface_set: SurfaceSet) -> SourceGeometry:
    """
    Joins the sphere and box points in surface_id order.
    """

    parts = [
        equal_area_zonal_sphere(surface) if surface.surface_type == "sphere" else midpoint_box(surface)
        for surface in surface_set.surfaces
    ]
    points, normals, area = (np.concatenate([part[index] for part in parts]) for index in range(3))
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(normals)):
        raise AssertionError("surface geometry contains non-finite coordinates or normals")
    if not np.all(np.isfinite(area)) or np.any(area <= 0.0):
        raise AssertionError("surface geometry areas must be finite and positive")
    surface_ids = [np.full(surface.point_count, surface.surface_id, dtype=np.int32) for surface in surface_set.surfaces]
    return SourceGeometry(
        points=points, normals=normals, area=area, global_size=surface_set.global_size,
        source_slice=slice(0, surface_set.global_size), surface_set=surface_set,
        surface_ids=np.concatenate(surface_ids),
    )


def monopole_center(geometry: SourceGeometry) -> np.ndarray:
    """
    Center of the sphere, or the origin without a sphere.
    """

    for surface in geometry.surface_set.surfaces:
        if surface.surface_type == "sphere":
            return np.asarray(surface.center, dtype=np.float64)
    return np.zeros(3, dtype=np.float64)


def analytic_monopole_fields(
    points: np.ndarray, source_center: np.ndarray, source_time: float, *, frequency: float, q0: float, rho0: float,
    sound_speed: float, density_mode: str,
) -> MonopoleFields:
    """
    Pressure, velocity and their time derivatives of an outgoing monopole.
    """

    points = np.asarray(points, dtype=np.float64)
    center = np.asarray(source_center, dtype=np.float64)
    radial = points - center[None, :]
    radius = np.linalg.norm(radial, axis=1)
    if np.any(~np.isfinite(radius)) or np.any(radius <= 0.0):
        raise ValueError("all surface points must have positive distance from the monopole center")
    radial_hat = radial / radius[:, None]
    omega = 2.0 * math.pi * float(frequency)
    # Retarded phase at each point
    phase = omega * (float(source_time) - radius / float(sound_speed))

    p = rho0 * q0 * omega * np.cos(phase) / (4.0 * math.pi * radius)
    p_dot = -rho0 * q0 * omega**2 * np.sin(phase) / (4.0 * math.pi * radius)
    # Radial velocity with near-field and far-field terms
    u_r = q0 * (np.sin(phase) + (omega * radius / sound_speed) * np.cos(phase)) / (4.0 * math.pi * radius**2)
    u_r_dot = q0 * omega * (
        np.cos(phase) - (omega * radius / sound_speed) * np.sin(phase)
    ) / (4.0 * math.pi * radius**2)

    # density_mode none, constant or analytic
    rho = None
    rho_dot = None
    if density_mode == "constant":
        rho = np.full(points.shape[0], rho0, dtype=np.float64)
        rho_dot = np.zeros(points.shape[0], dtype=np.float64)
    elif density_mode == "analytic":
        rho = rho0 + p / sound_speed**2
        rho_dot = p_dot / sound_speed**2
        if np.any(rho <= 0.0):
            raise ValueError("analytic density became non-positive")
    elif density_mode != "none":
        raise ValueError(f"unknown density mode '{density_mode}'")
    return MonopoleFields(
        p=p, p_dot=p_dot, u=u_r[:, None] * radial_hat, u_dot=u_r_dot[:, None] * radial_hat, rho=rho, rho_dot=rho_dot
    )


def dynamic_meta(*, start_time: float, dt: float, step: int, rank_count: int) -> np.ndarray:
    """
    meta of one step: time, dt and the step number twice, once per rank.
    """

    time_value = start_time + (step - 1) * dt
    return np.tile(np.asarray([time_value, dt, float(step), float(step)], dtype=np.float64), int(rank_count))


def _dynamic_values(fields: MonopoleFields) -> dict[str, np.ndarray]:
    values = {"p": fields.p, "p_dot": fields.p_dot}
    values.update({f"u_{axis}": fields.u[:, index] for index, axis in enumerate("xyz")})
    values.update({f"u_dot_{axis}": fields.u_dot[:, index] for index, axis in enumerate("xyz")})
    if fields.rho is not None:
        values.update(rho=fields.rho, rho_dot=fields.rho_dot)
    return values


def _stream_attributes(surface_set: SurfaceSet) -> dict[str, str | np.ndarray]:
    """
    Stream attributes such as surface_offsets and sphere_radius.
    """

    surfaces = surface_set.surfaces
    spheres = [surface for surface in surfaces if surface.surface_type == "sphere"]
    boxes = [surface for surface in surfaces if surface.surface_type == "box"]
    has_open_boxes = any(box.open_faces for box in boxes)
    # Version 1.1 of the stream attributes with open box faces, else 1.0
    attributes: dict[str, str | np.ndarray] = {
        "contract_name": "aconeko.permeable_fwh",
        "contract_version": "1.1" if has_open_boxes else "1.0",
        "contract_real_type": "float64",
        "index_order": "surface_id_ascending/surface_specific_v1",
        "surface_count": np.asarray([len(surfaces)], dtype=np.int32),
        "surface_ids": np.asarray([surface.surface_id for surface in surfaces], dtype=np.int32),
        "surface_types": np.asarray(
            [1 if surface.surface_type == "sphere" else 2 for surface in surfaces], dtype=np.int32
        ),
        "surface_offsets": np.asarray(surface_set.surface_offsets, dtype=np.int64),
        "box_count": np.asarray([len(boxes)], dtype=np.int32),
        "box_quadrature": "cell_centered_midpoint",
        "density_policy": "compressible_actual",
        "pressure_reference": np.asarray([0.0], dtype=np.float64),
    }
    for sphere in spheres:
        attributes["sphere_surface_id"] = np.asarray([sphere.surface_id], dtype=np.int32)
        attributes["sphere_center"] = np.asarray(sphere.center, dtype=np.float64)
        attributes["sphere_radius"] = np.asarray([sphere.radius], dtype=np.float64)
        attributes["sphere_n_points"] = np.asarray([sphere.n_points], dtype=np.int32)
    if boxes:
        attributes["box_surface_ids"] = np.asarray([box.surface_id for box in boxes], dtype=np.int32)
        attributes["box_min_corners"] = np.asarray([box.min_corner for box in boxes], dtype=np.float64)
        attributes["box_max_corners"] = np.asarray([box.max_corner for box in boxes], dtype=np.float64)
        attributes["box_resolutions"] = np.asarray([box.n_cells for box in boxes], dtype=np.int32)
    if has_open_boxes:
        attributes["box_open_faces"] = np.asarray(
            [sum(1 << BOX_FACE_ORDER.index(face) for face in box.open_faces) for box in boxes], dtype=np.int32
        )
    return attributes


def _mpi_context():

    size = 1
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        try:
            size = max(1, int(os.environ[name]))
            break
        except (KeyError, ValueError):
            continue
    if size <= 1:
        return None, 0, 1
    try:
        from mpi4py import MPI
    except Exception as exc:  # pragma: no cover - installation dependent
        raise RuntimeError("multi-rank launch requires mpi4py") from exc
    comm = MPI.COMM_WORLD
    return comm, int(comm.Get_rank()), int(comm.Get_size())


def _print_geometry_summary(geometry: SourceGeometry) -> None:
    surface_set = geometry.surface_set
    print(
        f"[permeable_stream_source] geometry surfaces={len(surface_set.surfaces)} "
        f"points={geometry.global_size} offsets={list(surface_set.surface_offsets)}",
        flush=True,
    )
    for index, surface in enumerate(surface_set.surfaces):
        start, stop = surface_set.point_range(index)
        message = (
            f"[permeable_stream_source] surface_id={surface.surface_id} type={surface.surface_type} "
            f"points={surface.point_count} area={float(np.sum(geometry.area[start:stop])):.16e}"
        )
        if surface.surface_type == "sphere":
            spacing = math.sqrt(4.0 * math.pi * surface.radius**2 / surface.n_points)
            message += f" achieved_mean_spacing={spacing:.16e}"
        print(message, flush=True)


def publish(args, geometry: SourceGeometry) -> int:
    """
    Writes the static step, one step per source time and a final marker step.
    """

    try:
        import adios2.bindings as adios2
    except Exception as exc:  # pragma: no cover - installation dependent
        raise RuntimeError("adios2 Python bindings are required to write the stream") from exc

    comm, rank, rank_count = _mpi_context()
    if comm is not None and not bool(getattr(adios2, "is_built_with_mpi", False)):
        raise RuntimeError("multi-rank launch requires ADIOS2 Python bindings built with MPI")
    ad = adios2.ADIOS(comm) if comm is not None else adios2.ADIOS()
    io = ad.DeclareIO(args.io_name)
    io.SetEngine("SST")
    # Wait for one reader and block when the queue of one step is full
    io.SetParameter("RendezvousReaderCount", "1")
    io.SetParameter("QueueLimit", "1")
    io.SetParameter("QueueFullPolicy", "Block")
    for name, values in _stream_attributes(geometry.surface_set).items():
        io.DefineAttribute(name, values)

    n = geometry.global_size
    # float64 variables with one value per surface point
    names = (
        "x", "y", "z", "nx", "ny", "nz", "area", "p", "p_dot", "u_x", "u_y", "u_z", "u_dot_x", "u_dot_y", "u_dot_z",
    )
    sizes = {name: (n, np.float64) for name in names}
    sizes["surface_id"] = (n, np.int32)
    sizes["meta"] = (4 * rank_count, np.float64)
    if args.density_mode != "none":
        sizes.update(rho=(n, np.float64), rho_dot=(n, np.float64))
    variables, selections = {}, {}
    for name, (size, dtype) in sizes.items():
        start = 4 * rank if name == "meta" else rank * size // rank_count
        count = 4 if name == "meta" else (rank + 1) * size // rank_count - start
        sample = np.empty(count, dtype=dtype)
        variables[name] = io.DefineVariable(name, sample, [size], [start], [count], adios2.ConstantDims)
        selections[name] = (start, count)

    def put(name, values):
        start, count = selections[name]
        if count:
            local = np.ascontiguousarray(np.asarray(values).reshape(-1)[start : start + count])
            engine.Put(variables[name], local, adios2.Mode.Sync)

    engine = io.Open(args.stream_name, adios2.Mode.Write)
    if rank == 0:
        print(
            f"[permeable_stream_source] writing {args.steps} dynamic steps of "
            f"{n} point(s) on '{args.stream_name}' (SST, ranks={rank_count})",
            flush=True,
        )

    source_center = monopole_center(geometry)
    # Wait between steps for max_steps_per_second
    interval = 0.0 if args.max_steps_per_second == 0.0 else 1.0 / args.max_steps_per_second
    next_step_time = time.monotonic()
    try:
        # Static step: x, y, z, nx, ny, nz, area and surface_id
        engine.BeginStep()
        for index, axis in enumerate("xyz"):
            put(axis, geometry.points[:, index])
        for index, axis in enumerate("xyz"):
            put(f"n{axis}", geometry.normals[:, index])
        put("area", geometry.area)
        put("surface_id", geometry.surface_ids)
        engine.EndStep()

        for step in range(1, args.steps + 1):
            if interval:
                delay = next_step_time - time.monotonic()
                if delay > 0.0:
                    time.sleep(delay)
                next_step_time = max(next_step_time + interval, time.monotonic())

            # Monopole fields and meta at the source time of the step
            source_time = args.start_time + (step - 1) * args.dt
            fields = analytic_monopole_fields(
                geometry.points, source_center, source_time, frequency=args.frequency, q0=args.q0, rho0=args.density,
                sound_speed=args.sound_speed, density_mode=args.density_mode,
            )
            values = _dynamic_values(fields)
            values["meta"] = dynamic_meta(start_time=args.start_time, dt=args.dt, step=step, rank_count=rank_count)
            engine.BeginStep()
            for name, array in values.items():
                put(name, array)
            engine.EndStep()

        # Final step with negative step numbers in meta
        engine.BeginStep()
        put("meta", np.tile(np.asarray([0.0, 0.0, -1.0, -1.0], dtype=np.float64), rank_count))
        engine.EndStep()
    finally:
        engine.Close()

    if rank == 0:
        print("[permeable_stream_source] final marker sent, stream closed.", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write analytic permeable FW-H surfaces to an ADIOS2 SST stream.")
    parser.add_argument("--stream-name", default="PermeableFwhStream")
    parser.add_argument("--io-name", default="permeable_fwh_insitu_io")
    parser.add_argument("--surfaces", required=True, help="Inline JSON or a JSON file with the sphere/boxes schema")
    parser.add_argument("--frequency", type=float, default=DEFAULT_FREQUENCY)
    parser.add_argument("--q0", type=float, default=DEFAULT_Q0)
    parser.add_argument("--density", type=float, default=DEFAULT_RHO0)
    parser.add_argument("--sound-speed", type=float, default=DEFAULT_SOUND_SPEED)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--start-time", type=float, default=DEFAULT_START_TIME)
    parser.add_argument(
        "--density-mode",
        choices=("none", "constant", "analytic"),
        default="none",
        help="Omit the density pair, write density/0, or write density+p/c^2 and p_dot/c^2",
    )
    parser.add_argument(
        "--max-steps-per-second", type=float, default=0.0, help="Maximum steps per second, zero for no limit"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate geometry/fields without importing MPI or opening SST",
    )
    return parser


def _validate_cli(args) -> None:
    """
    At least two steps and positive frequency, q0, density, sound speed and dt.
    """
    positive = {
        "--frequency": args.frequency, "--q0": args.q0, "--density": args.density, "--sound-speed": args.sound_speed,
        "--dt": args.dt,
    }
    for label, value in positive.items():
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} must be finite and positive")
    if args.steps < 2:
        raise ValueError("--steps must be at least 2")
    if not np.isfinite(args.start_time):
        raise ValueError("--start-time must be finite")
    if not np.isfinite(args.max_steps_per_second) or args.max_steps_per_second < 0.0:
        raise ValueError("--max-steps-per-second must be finite and nonnegative")
    if 0.0 < args.max_steps_per_second < 1.0 / 300.0:
        raise ValueError("--max-steps-per-second must not request a per-step wait above 300 seconds")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _validate_cli(args)
        geometry = build_surface_geometry(load_surface_spec(args.surfaces))
        _print_geometry_summary(geometry)
        fields = analytic_monopole_fields(
            geometry.points, monopole_center(geometry), args.start_time, frequency=args.frequency, q0=args.q0,
            rho0=args.density, sound_speed=args.sound_speed, density_mode=args.density_mode,
        )
        for name, values in _dynamic_values(fields).items():
            if not np.all(np.isfinite(values)):
                raise AssertionError(f"self-check failed for dynamic field '{name}'")
        if args.dry_run:
            print("[permeable_stream_source] dry-run self-check passed.", flush=True)
            return 0
        return publish(args, geometry)
    except (AssertionError, OSError, RuntimeError, ValueError) as exc:
        print(f"[permeable_stream_source] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
