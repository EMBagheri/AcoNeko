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


# Stream contract aconeko.permeable_fwh, version 1.1 with open box faces
CONTRACT_NAME = "aconeko.permeable_fwh"
CONTRACT_VERSION = "1.0"
OPEN_FACES_CONTRACT_VERSION = "1.1"
INDEX_ORDER = "surface_id_ascending/surface_specific_v1"
# Box faces x_min to z_max, bit i set for an open face i
BOX_FACE_ORDER = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
BOX_FACE_BITS = {face: 1 << index for index, face in enumerate(BOX_FACE_ORDER)}

DEFAULT_FREQUENCY = 100.0
DEFAULT_Q0 = 1.0 / 3000.0
DEFAULT_RHO0 = 1.2
DEFAULT_SOUND_SPEED = 343.0
DEFAULT_DT = 2.5e-5
DEFAULT_STEPS = 1601
DEFAULT_START_TIME = -0.005

# float64 variables with one value per surface point
POINT_FLOAT_VARIABLES = (
    "x",
    "y",
    "z",
    "nx",
    "ny",
    "nz",
    "area",
    "p",
    "p_dot",
    "u_x",
    "u_y",
    "u_z",
    "u_dot_x",
    "u_dot_y",
    "u_dot_z",
)
STATIC_VARIABLES = ("x", "y", "z", "nx", "ny", "nz", "area", "surface_id")
DYNAMIC_VARIABLES = (
    "p",
    "p_dot",
    "u_x",
    "u_y",
    "u_z",
    "u_dot_x",
    "u_dot_y",
    "u_dot_z",
)
DENSITY_VARIABLES = ("rho", "rho_dot")


@dataclass(frozen=True)
class SurfaceDefinition:
    """
    Sphere or box read from the surfaces JSON.
    """

    surface_id: int
    surface_type: str
    center: tuple[float, float, float] | None = None
    radius: float | None = None
    n_points: int | None = None
    min_corner: tuple[float, float, float] | None = None
    max_corner: tuple[float, float, float] | None = None
    n_cells: tuple[int, int, int] | None = None
    open_faces: tuple[str, ...] = ()

    @property
    def point_count(self) -> int:
        """
        n_points of a sphere, or the cells of the closed faces of a box.
        """
        if self.surface_type == "sphere":
            assert self.n_points is not None
            return self.n_points
        assert self.n_cells is not None
        nx, ny, nz = self.n_cells
        face_counts = (
            ("x_min", ny * nz),
            ("x_max", ny * nz),
            ("y_min", nx * nz),
            ("y_max", nx * nz),
            ("z_min", nx * ny),
            ("z_max", nx * ny),
        )
        return sum(count for face, count in face_counts if face not in self.open_faces)

    @property
    def open_face_mask(self) -> int:
        return sum(BOX_FACE_BITS[face] for face in self.open_faces)


@dataclass(frozen=True)
class SurfaceGeometry:
    """
    Geometry of all surfaces in surface_id order, split by offsets.
    """

    surfaces: tuple[SurfaceDefinition, ...]
    offsets: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    area: np.ndarray
    surface_ids: np.ndarray
    achieved_mean_spacing: Mapping[int, float]

    @property
    def global_size(self) -> int:
        return int(self.points.shape[0])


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


def load_surface_spec(value: str | Path | Mapping[str, Any]) -> tuple[SurfaceDefinition, ...]:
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

    definitions: list[SurfaceDefinition] = []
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
            raise ValueError(
                f"surfaces.sphere contains unknown key(s): {unknown}"
            )
        surface_id = sphere["surface_id"]
        if not _is_integer(surface_id):
            raise ValueError("sphere.surface_id must be a nonnegative int32")
        surface_id = int(surface_id)
        if not 0 <= surface_id <= np.iinfo(np.int32).max:
            raise ValueError("sphere.surface_id must be a nonnegative int32")
        n_points = sphere["n_points"]
        if not _is_integer(n_points) or int(n_points) < 32:
            raise ValueError("sphere.n_points must be an integer >= 32")
        try:
            radius = float(sphere["radius"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("sphere.radius must be finite and positive") from exc
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("sphere.radius must be finite and positive")
        definitions.append(
            SurfaceDefinition(
                surface_id=surface_id,
                surface_type="sphere",
                center=_vector3(sphere["center"], "sphere.center"),
                radius=radius,
                n_points=int(n_points),
            )
        )

    # Boxes: min_corner, max_corner, n_cells and open_faces
    boxes = raw.get("boxes", [])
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
        unknown = sorted(
            set(box) - required - {"quadrature", "open_faces"}
        )
        if unknown:
            raise ValueError(f"{label} contains unknown key(s): {unknown}")
        if "quadrature" in box and box["quadrature"] != "cell_centered_midpoint":
            raise ValueError(f"{label}.quadrature must be 'cell_centered_midpoint'")
        surface_id = box["surface_id"]
        if not _is_integer(surface_id):
            raise ValueError(f"{label}.surface_id must be a nonnegative int32")
        surface_id = int(surface_id)
        if not 0 <= surface_id <= np.iinfo(np.int32).max:
            raise ValueError(f"{label}.surface_id must be a nonnegative int32")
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
            raise ValueError(
                f"{label}.open_faces must contain unique names from "
                "['x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max']"
            )
        if len(open_faces) == len(BOX_FACE_ORDER):
            raise ValueError(f"{label}.open_faces must keep at least one face")
        definitions.append(
            SurfaceDefinition(
                surface_id=surface_id,
                surface_type="box",
                min_corner=minimum,
                max_corner=maximum,
                n_cells=tuple(int(component) for component in cells),
                open_faces=tuple(
                    face for face in BOX_FACE_ORDER if face in open_faces
                ),
            )
        )

    if not definitions:
        raise ValueError("--surfaces must contain a sphere and/or at least one box")
    surface_ids = [surface.surface_id for surface in definitions]
    if len(set(surface_ids)) != len(surface_ids):
        raise ValueError("surface_id values must be unique")
    return tuple(sorted(definitions, key=lambda surface: surface.surface_id))


def _assert_relative_area(actual: float, expected: float, label: str) -> None:
    """
    Compares the area sum with the analytic area.
    """
    relative_error = abs(float(actual) - float(expected)) / abs(float(expected))
    if relative_error > 1.0e-12:
        raise AssertionError(
            f"{label} area sum {actual:.16e} differs from analytic area "
            f"{expected:.16e} by relative error {relative_error:.3e}"
        )


def equal_area_zonal_sphere(
    definition: SurfaceDefinition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Points of equal area on latitude bands of the sphere.
    """

    assert definition.surface_type == "sphere"
    assert definition.center is not None
    assert definition.radius is not None
    assert definition.n_points is not None
    center = np.asarray(definition.center, dtype=np.float64)
    radius = float(definition.radius)
    n_points = int(definition.n_points)

    # n_bands of width dtheta, close to the mean point spacing
    target_dtheta = math.sqrt(4.0 * math.pi / n_points)
    n_bands = max(1, int(math.floor(math.pi / target_dtheta + 0.5)))
    dtheta = math.pi / n_bands
    boundaries = np.arange(n_bands + 1, dtype=np.float64) * dtheta
    band_area = 2.0 * math.pi * radius**2 * (
        np.cos(boundaries[:-1]) - np.cos(boundaries[1:])
    )
    # Points per band in proportion to its area, largest remainders first
    ideal_counts = n_points * band_area / (4.0 * math.pi * radius**2)
    band_counts = np.floor(ideal_counts).astype(np.int64)
    deficit = n_points - int(np.sum(band_counts))
    fractional = ideal_counts - band_counts
    order = sorted(range(n_bands), key=lambda index: (-float(fractional[index]), index))
    for index in order[:deficit]:
        band_counts[index] += 1
    if int(np.sum(band_counts)) != n_points or np.any(band_counts <= 0):
        raise AssertionError("equal-area sphere largest-remainder allocation failed")

    points = np.empty((n_points, 3), dtype=np.float64)
    normals = np.empty((n_points, 3), dtype=np.float64)
    area = np.empty(n_points, dtype=np.float64)
    offset = 0
    for band_index, count_value in enumerate(band_counts):
        count = int(count_value)
        theta = (band_index + 0.5) * dtheta
        dphi = 2.0 * math.pi / count
        # Shift phi by half a spacing on every other band
        phi0 = 0.5 * dphi * ((band_index + 1) % 2)
        phi = phi0 + np.arange(count, dtype=np.float64) * dphi
        sin_theta = math.sin(theta)
        band_normals = np.column_stack(
            (
                sin_theta * np.cos(phi),
                sin_theta * np.sin(phi),
                np.full(count, math.cos(theta), dtype=np.float64),
            )
        )
        stop = offset + count
        normals[offset:stop] = band_normals
        points[offset:stop] = center[None, :] + radius * band_normals
        area[offset:stop] = float(band_area[band_index]) / count
        offset = stop

    expected_area = 4.0 * math.pi * radius**2
    _assert_relative_area(float(np.sum(area)), expected_area, f"sphere surface_id={definition.surface_id}")
    mean_spacing = math.sqrt(expected_area / n_points)
    return points, normals, area, mean_spacing


def midpoint_box(
    definition: SurfaceDefinition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cell midpoints on the closed faces of a box, face by face from x_min to z_max.
    """

    assert definition.surface_type == "box"
    assert definition.min_corner is not None
    assert definition.max_corner is not None
    assert definition.n_cells is not None
    minimum = np.asarray(definition.min_corner, dtype=np.float64)
    maximum = np.asarray(definition.max_corner, dtype=np.float64)
    nx, ny, nz = definition.n_cells
    # spacing: box length over n_cells in x, y and z
    spacing = (maximum - minimum) / np.asarray((nx, ny, nz), dtype=np.float64)
    count = definition.point_count
    points = np.empty((count, 3), dtype=np.float64)
    normals = np.zeros((count, 3), dtype=np.float64)
    area = np.empty(count, dtype=np.float64)
    offset = 0

    def add_face(
        axis: int,
        side: int,
        outer_axis: int,
        inner_axis: int,
        n_outer: int,
        n_inner: int,
    ) -> None:
        nonlocal offset
        for outer in range(n_outer):
            for inner in range(n_inner):
                point = minimum.copy()
                point[axis] = minimum[axis] if side < 0 else maximum[axis]
                point[outer_axis] += (outer + 0.5) * spacing[outer_axis]
                point[inner_axis] += (inner + 0.5) * spacing[inner_axis]
                points[offset] = point
                normals[offset, axis] = float(side)
                area[offset] = spacing[outer_axis] * spacing[inner_axis]
                offset += 1

    faces = (
        ("x_min", 0, -1, 1, 2, ny, nz),
        ("x_max", 0, +1, 1, 2, ny, nz),
        ("y_min", 1, -1, 0, 2, nx, nz),
        ("y_max", 1, +1, 0, 2, nx, nz),
        ("z_min", 2, -1, 0, 1, nx, ny),
        ("z_max", 2, +1, 0, 1, nx, ny),
    )
    for face, axis, side, outer_axis, inner_axis, n_outer, n_inner in faces:
        if face not in definition.open_faces:
            add_face(axis, side, outer_axis, inner_axis, n_outer, n_inner)
    if offset != count:
        raise AssertionError("midpoint box point-count construction failed")

    lengths = maximum - minimum
    face_areas = (
        ("x_min", lengths[1] * lengths[2]),
        ("x_max", lengths[1] * lengths[2]),
        ("y_min", lengths[0] * lengths[2]),
        ("y_max", lengths[0] * lengths[2]),
        ("z_min", lengths[0] * lengths[1]),
        ("z_max", lengths[0] * lengths[1]),
    )
    expected_area = sum(
        face_area
        for face, face_area in face_areas
        if face not in definition.open_faces
    )
    _assert_relative_area(float(np.sum(area)), float(expected_area), f"box surface_id={definition.surface_id}")
    return points, normals, area


def build_surface_geometry(
    surfaces: tuple[SurfaceDefinition, ...] | str | Path | Mapping[str, Any],
) -> SurfaceGeometry:
    """
    Joins the sphere and box points in surface_id order.
    """

    definitions = surfaces if isinstance(surfaces, tuple) else load_surface_spec(surfaces)
    if not definitions or any(not isinstance(item, SurfaceDefinition) for item in definitions):
        raise ValueError("surfaces must be validated SurfaceDefinition entries")
    definitions = tuple(sorted(definitions, key=lambda surface: surface.surface_id))

    point_parts: list[np.ndarray] = []
    normal_parts: list[np.ndarray] = []
    area_parts: list[np.ndarray] = []
    id_parts: list[np.ndarray] = []
    offsets = [0]
    mean_spacing: dict[int, float] = {}
    for definition in definitions:
        if definition.surface_type == "sphere":
            points, normals, area, spacing = equal_area_zonal_sphere(definition)
            mean_spacing[definition.surface_id] = spacing
        else:
            points, normals, area = midpoint_box(definition)
        point_parts.append(points)
        normal_parts.append(normals)
        area_parts.append(area)
        id_parts.append(np.full(points.shape[0], definition.surface_id, dtype=np.int32))
        offsets.append(offsets[-1] + points.shape[0])

    points = np.ascontiguousarray(np.concatenate(point_parts), dtype=np.float64)
    normals = np.ascontiguousarray(np.concatenate(normal_parts), dtype=np.float64)
    area = np.ascontiguousarray(np.concatenate(area_parts), dtype=np.float64)
    surface_ids = np.ascontiguousarray(np.concatenate(id_parts), dtype=np.int32)
    # Unit normals and positive areas
    normal_magnitude = np.linalg.norm(normals, axis=1)
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(normals)):
        raise AssertionError("surface geometry contains non-finite coordinates or normals")
    if not np.allclose(normal_magnitude, 1.0, rtol=1.0e-12, atol=1.0e-12):
        raise AssertionError("surface geometry normals are not unit length")
    if not np.all(np.isfinite(area)) or np.any(area <= 0.0):
        raise AssertionError("surface geometry areas must be finite and positive")
    return SurfaceGeometry(
        surfaces=definitions,
        offsets=np.asarray(offsets, dtype=np.int64),
        points=points,
        normals=normals,
        area=area,
        surface_ids=surface_ids,
        achieved_mean_spacing=mean_spacing,
    )


def monopole_center(geometry: SurfaceGeometry) -> np.ndarray:
    """
    Center of the sphere, or the origin without a sphere.
    """

    for surface in geometry.surfaces:
        if surface.surface_type == "sphere":
            assert surface.center is not None
            return np.asarray(surface.center, dtype=np.float64)
    return np.zeros(3, dtype=np.float64)


def analytic_monopole_fields(
    points: np.ndarray,
    source_center: np.ndarray,
    source_time: float,
    *,
    frequency: float,
    q0: float,
    rho0: float,
    sound_speed: float,
    density_mode: str,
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
    u_r = q0 * (
        np.sin(phase) + (omega * radius / sound_speed) * np.cos(phase)
    ) / (4.0 * math.pi * radius**2)
    u_r_dot = q0 * omega * (
        np.cos(phase) - (omega * radius / sound_speed) * np.sin(phase)
    ) / (4.0 * math.pi * radius**2)
    u = u_r[:, None] * radial_hat
    u_dot = u_r_dot[:, None] * radial_hat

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
        p=np.ascontiguousarray(p),
        p_dot=np.ascontiguousarray(p_dot),
        u=np.ascontiguousarray(u),
        u_dot=np.ascontiguousarray(u_dot),
        rho=None if rho is None else np.ascontiguousarray(rho),
        rho_dot=None if rho_dot is None else np.ascontiguousarray(rho_dot),
    )


def split_slab(global_size: int, rank: int, size: int) -> tuple[int, int]:
    """
    Start and count of the points of one rank.
    """

    if global_size < 0 or size < 1 or not 0 <= rank < size:
        raise ValueError("split_slab requires global_size>=0, size>=1, and 0<=rank<size")
    start = rank * global_size // size
    stop = (rank + 1) * global_size // size
    return start, stop - start


def dynamic_meta(
    *,
    start_time: float,
    dt: float,
    step: int,
    rank_count: int,
) -> np.ndarray:
    """
    meta of one step: time, dt and the step number twice, once per rank.
    """

    time_value = start_time + (step - 1) * dt
    block = np.asarray(
        [time_value, dt, float(step), float(step)],
        dtype=np.float64,
    )
    return np.tile(block, int(rank_count))


def _launcher_size() -> int:
    for name in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        value = os.environ.get(name)
        if value is not None:
            try:
                return max(1, int(value))
            except ValueError:
                continue
    return 1


def _mpi_context():

    if _launcher_size() <= 1:
        return None, 0, 1
    try:
        from mpi4py import MPI
    except Exception as exc:  # pragma: no cover - installation dependent
        raise RuntimeError("multi-rank launch requires mpi4py") from exc
    comm = MPI.COMM_WORLD
    return comm, int(comm.Get_rank()), int(comm.Get_size())


def _point_values(geometry: SurfaceGeometry) -> dict[str, np.ndarray]:
    return {
        "x": geometry.points[:, 0],
        "y": geometry.points[:, 1],
        "z": geometry.points[:, 2],
        "nx": geometry.normals[:, 0],
        "ny": geometry.normals[:, 1],
        "nz": geometry.normals[:, 2],
        "area": geometry.area,
        "surface_id": geometry.surface_ids,
    }


def _dynamic_values(fields: MonopoleFields) -> dict[str, np.ndarray]:
    values = {
        "p": fields.p,
        "p_dot": fields.p_dot,
        "u_x": fields.u[:, 0],
        "u_y": fields.u[:, 1],
        "u_z": fields.u[:, 2],
        "u_dot_x": fields.u_dot[:, 0],
        "u_dot_y": fields.u_dot[:, 1],
        "u_dot_z": fields.u_dot[:, 2],
    }
    if fields.rho is not None:
        assert fields.rho_dot is not None
        values["rho"] = fields.rho
        values["rho_dot"] = fields.rho_dot
    return values


def _contract_attributes(
    geometry: SurfaceGeometry,
    *,
    density_mode: str,
) -> dict[str, str | np.ndarray]:
    """
    Stream attributes such as surface_offsets and sphere_radius.
    """
    surfaces = geometry.surfaces
    spheres = [surface for surface in surfaces if surface.surface_type == "sphere"]
    boxes = [surface for surface in surfaces if surface.surface_type == "box"]
    offsets = geometry.offsets.copy()

    surface_types = np.asarray(
        [1 if surface.surface_type == "sphere" else 2 for surface in surfaces],
        dtype=np.int32,
    )
    has_open_boxes = any(box.open_faces for box in boxes)
    version = OPEN_FACES_CONTRACT_VERSION if has_open_boxes else CONTRACT_VERSION

    attributes: dict[str, str | np.ndarray] = {
        "contract_name": CONTRACT_NAME,
        "contract_version": version,
        "contract_real_type": "float64",
        "index_order": INDEX_ORDER,
        "surface_count": np.asarray([len(surfaces)], dtype=np.int32),
        "surface_ids": np.asarray([surface.surface_id for surface in surfaces], dtype=np.int32),
        "surface_types": surface_types,
        "surface_offsets": np.asarray(offsets, dtype=np.int64),
        "box_count": np.asarray([len(boxes)], dtype=np.int32),
        "box_quadrature": "cell_centered_midpoint",
        "density_policy": "compressible_actual",
        "pressure_reference": np.asarray([0.0], dtype=np.float64),
    }
    if spheres:
        sphere = spheres[0]
        attributes.update(
            {
                "sphere_surface_id": np.asarray([sphere.surface_id], dtype=np.int32),
                "sphere_center": np.asarray(sphere.center, dtype=np.float64),
                "sphere_radius": np.asarray([sphere.radius], dtype=np.float64),
                "sphere_n_points": np.asarray([sphere.n_points], dtype=np.int32),
            }
        )
    if boxes:
        attributes.update(
            {
                "box_surface_ids": np.asarray(
                    [surface.surface_id for surface in boxes], dtype=np.int32
                ),
                "box_min_corners": np.asarray(
                    [surface.min_corner for surface in boxes], dtype=np.float64
                ),
                "box_max_corners": np.asarray(
                    [surface.max_corner for surface in boxes], dtype=np.float64
                ),
                "box_resolutions": np.asarray(
                    [surface.n_cells for surface in boxes], dtype=np.int32
                ),
            }
        )
        if has_open_boxes:
            attributes["box_open_faces"] = np.asarray(
                [surface.open_face_mask for surface in boxes], dtype=np.int32
            )
    return attributes


def _definition_sizes(
    geometry: SurfaceGeometry,
    *,
    rank_count: int,
    density_mode: str,
) -> dict[str, tuple[int, np.dtype]]:
    sizes: dict[str, tuple[int, np.dtype]] = {
        name: (geometry.global_size, np.dtype(np.float64)) for name in POINT_FLOAT_VARIABLES
    }
    sizes["surface_id"] = (geometry.global_size, np.dtype(np.int32))
    sizes["meta"] = (4 * rank_count, np.dtype(np.float64))
    if density_mode != "none":
        sizes.update(
            {name: (geometry.global_size, np.dtype(np.float64)) for name in DENSITY_VARIABLES}
        )
    return sizes


def _selection_for(name: str, global_size: int, rank: int, rank_count: int) -> tuple[int, int]:
    if name == "meta" and global_size == 4 * rank_count:
        return 4 * rank, 4
    return split_slab(global_size, rank, rank_count)


def _define_variables(io, adios2, sizes, rank: int, rank_count: int):
    variables = {}
    selections = {}
    for name, (global_size, dtype) in sizes.items():
        start, count = _selection_for(name, global_size, rank, rank_count)
        sample = np.empty(count, dtype=dtype)
        variables[name] = io.DefineVariable(
            name,
            sample,
            [global_size],
            [start],
            [count],
            adios2.ConstantDims,
        )
        selections[name] = (start, count)
    return variables, selections


def _put_global(engine, adios2, variable, values: np.ndarray, selection: tuple[int, int]) -> None:
    start, count = selection
    if count == 0:
        return
    local = np.ascontiguousarray(np.asarray(values)[start : start + count])
    engine.Put(variable, local, adios2.Mode.Sync)


def _print_geometry_summary(geometry: SurfaceGeometry, *, rank: int = 0) -> None:
    if rank != 0:
        return
    print(
        f"[permeable_stream_source] geometry surfaces={len(geometry.surfaces)} "
        f"points={geometry.global_size} offsets={geometry.offsets.tolist()}",
        flush=True,
    )
    for surface in geometry.surfaces:
        start_index = list(geometry.surfaces).index(surface)
        start = int(geometry.offsets[start_index])
        stop = int(geometry.offsets[start_index + 1])
        area_sum = float(np.sum(geometry.area[start:stop]))
        message = (
            f"[permeable_stream_source] surface_id={surface.surface_id} "
            f"type={surface.surface_type} points={surface.point_count} area={area_sum:.16e}"
        )
        if surface.surface_type == "sphere":
            message += (
                " achieved_mean_spacing="
                f"{geometry.achieved_mean_spacing[surface.surface_id]:.16e}"
            )
        print(message, flush=True)


def self_check(
    geometry: SurfaceGeometry,
    *,
    frequency: float,
    q0: float,
    rho0: float,
    sound_speed: float,
    start_time: float,
    density_mode: str,
) -> None:
    """
    Checks that the fields at start_time are finite on every point.
    """

    if split_slab(geometry.global_size, 0, 1) != (0, geometry.global_size):
        raise AssertionError("serial decomposition did not cover the global geometry")
    fields = analytic_monopole_fields(
        geometry.points,
        monopole_center(geometry),
        start_time,
        frequency=frequency,
        q0=q0,
        rho0=rho0,
        sound_speed=sound_speed,
        density_mode=density_mode,
    )
    for name, values in _dynamic_values(fields).items():
        if values.shape[0] != geometry.global_size or not np.all(np.isfinite(values)):
            raise AssertionError(f"self-check failed for dynamic field '{name}'")
    if fields.rho is not None and np.any(fields.rho <= 0.0):
        raise AssertionError("self-check density is not positive")


def publish(args, geometry: SurfaceGeometry) -> int:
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

    attributes = _contract_attributes(
        geometry,
        density_mode=args.density_mode,
    )
    for name, values in attributes.items():
        io.DefineAttribute(name, values)

    sizes = _definition_sizes(
        geometry,
        rank_count=rank_count,
        density_mode=args.density_mode,
    )
    variables, selections = _define_variables(io, adios2, sizes, rank, rank_count)

    engine = io.Open(args.stream_name, adios2.Mode.Write)
    if rank == 0:
        print(
            f"[permeable_stream_source] writing {args.steps} dynamic steps of "
            f"{geometry.global_size} point(s) on '{args.stream_name}' "
            f"(SST, ranks={rank_count})",
            flush=True,
        )

    static_values = _point_values(geometry)
    source_center = monopole_center(geometry)
    # Wait between steps for max_steps_per_second
    interval = 0.0 if args.max_steps_per_second == 0.0 else 1.0 / args.max_steps_per_second
    next_step_time = time.monotonic()
    try:
        # Static step: x, y, z, nx, ny, nz, area and surface_id
        engine.BeginStep()
        for name in STATIC_VARIABLES:
            if name in variables:
                _put_global(engine, adios2, variables[name], static_values[name], selections[name])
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
                geometry.points,
                source_center,
                source_time,
                frequency=args.frequency,
                q0=args.q0,
                rho0=args.rho0,
                sound_speed=args.sound_speed,
                density_mode=args.density_mode,
            )
            values = _dynamic_values(fields)
            values["meta"] = dynamic_meta(
                start_time=args.start_time,
                dt=args.dt,
                step=step,
                rank_count=rank_count,
            )

            engine.BeginStep()
            for name in (*DYNAMIC_VARIABLES, *DENSITY_VARIABLES, "meta"):
                if name not in variables:
                    continue
                source_values = np.asarray(values[name]).reshape(-1)
                _put_global(engine, adios2, variables[name], source_values, selections[name])
            engine.EndStep()

        # Final step with negative step numbers in meta
        marker = np.tile(np.asarray([0.0, 0.0, -1.0, -1.0], dtype=np.float64), rank_count)
        engine.BeginStep()
        _put_global(engine, adios2, variables["meta"], marker, selections["meta"])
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
    parser.add_argument(
        "--surfaces",
        required=True,
        help="Inline JSON or a JSON file with the sphere/boxes schema",
    )
    parser.add_argument("--frequency", type=float, default=DEFAULT_FREQUENCY)
    parser.add_argument("--q0", type=float, default=DEFAULT_Q0)
    parser.add_argument("--rho0", type=float, default=DEFAULT_RHO0)
    parser.add_argument("--sound-speed", type=float, default=DEFAULT_SOUND_SPEED)
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--start-time", type=float, default=DEFAULT_START_TIME)
    parser.add_argument(
        "--density-mode",
        choices=("none", "constant", "analytic"),
        default="none",
        help="Omit the density pair, write rho0/0, or write rho0+p/c^2 and p_dot/c^2",
    )
    parser.add_argument(
        "--max-steps-per-second",
        type=float,
        default=0.0,
        help="Maximum steps per second, zero for no limit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate geometry/fields without importing MPI or opening SST",
    )
    return parser


def _validate_cli(args) -> None:
    """
    At least two steps and positive frequency, q0, rho0, sound speed and dt.
    """
    positive = {
        "--frequency": args.frequency,
        "--q0": args.q0,
        "--rho0": args.rho0,
        "--sound-speed": args.sound_speed,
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
        surfaces = load_surface_spec(args.surfaces)
        geometry = build_surface_geometry(surfaces)
        _print_geometry_summary(geometry)
        self_check(
            geometry,
            frequency=args.frequency,
            q0=args.q0,
            rho0=args.rho0,
            sound_speed=args.sound_speed,
            start_time=args.start_time,
            density_mode=args.density_mode,
        )
        if args.dry_run:
            print("[permeable_stream_source] dry-run self-check passed.", flush=True)
            return 0
        return publish(args, geometry)
    except (AssertionError, OSError, RuntimeError, ValueError) as exc:
        print(f"[permeable_stream_source] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
