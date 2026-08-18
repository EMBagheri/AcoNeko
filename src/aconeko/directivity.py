"""
Directivity receivers on an arc, a circle or a hemisphere with their polar tables of band levels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray

PRESET_KINDS: tuple[str, ...] = ("arc", "circle", "hemisphere")
HEMISPHERE_RESOLUTION_NOTE = (
    "The half-sphere grid is equal-angle in latitude and longitude. The pole is sampled once."
)
_PARALLEL_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class DirectivityPreset:
    """
    Receiver points of one arc, circle or hemisphere.
    points has shape (n_points, 3).
    angles_deg holds the angle of each point in the plane, or its azimuth on a hemisphere.
    polar_angles_deg holds the polar angle of the hemisphere points.
    """

    kind: str
    center_m: Array
    radius_m: float
    reference_direction: Array
    samples: tuple[int, ...]
    points: Array
    angles_deg: Array
    plane_normal: Array | None = None
    polar_axis: Array | None = None
    polar_angles_deg: Array | None = None
    start_angle_deg: float | None = None
    stop_angle_deg: float | None = None

    @property
    def point_count(self) -> int:
        return int(self.points.shape[0])

    @property
    def axis(self) -> Array:
        """
        Plane normal of an arc or circle, or the pole of a hemisphere.
        """

        return self.plane_normal if self.polar_axis is None else self.polar_axis


class DirectivityPresetError(ValueError):
    """
    Raised for a preset with a degenerate geometry or invalid counts.
    """


def _finite_vector3(value, name: str) -> Array:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) or not np.all(np.isfinite(array)):
        raise DirectivityPresetError(
            f"{name} must be three finite "
            f"[x, y, z] components, got {value!r}."
        )
    return np.ascontiguousarray(array)


def _unit_vector(value, name: str) -> Array:
    array = _finite_vector3(value, name)
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm <= 0.0:
        raise DirectivityPresetError(
            f"{name} must have nonzero length, "
            f"got {value!r}."
        )
    return np.ascontiguousarray(array / norm)


def _in_plane_basis(axis: Array, reference, name: str) -> tuple[Array, Array]:
    """
    Returns the unit vectors e1 and e2 that span the plane normal to axis.
    """

    direction = _unit_vector(reference, name)
    tangential = direction - float(np.dot(direction, axis)) * axis
    norm = float(np.linalg.norm(tangential))
    if norm <= _PARALLEL_TOLERANCE:
        raise DirectivityPresetError(
            f"{name} is parallel to the preset "
            "axis."
        )
    e1 = np.ascontiguousarray(tangential / norm)
    e2 = np.ascontiguousarray(np.cross(axis, e1))
    return e1, e2


def _counts(samples, expected: int, label: str) -> tuple[int, ...]:
    try:
        values = tuple(samples)
    except TypeError as error:
        raise DirectivityPresetError(
            f"{label} samples must be a list of "
            f"{expected} integer count(s)."
        ) from error
    if len(values) != expected or any(
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        for value in values
    ):
        raise DirectivityPresetError(
            f"{label} samples must be a list of "
            f"{expected} integer count(s), got {samples!r}."
        )
    return tuple(int(value) for value in values)


def _radius(radius_m) -> float:
    value = float(radius_m)
    if not np.isfinite(value) or value <= 0.0:
        raise DirectivityPresetError(
            "radius_m must be finite and "
            f"strictly positive, got {radius_m!r}."
        )
    return value


def build_arc_preset(
    *,
    center_m,
    radius_m,
    plane_normal=(0.0, 0.0, 1.0),
    reference_direction=(1.0, 0.0, 0.0),
    start_angle_deg: float,
    stop_angle_deg: float,
    samples,
) -> DirectivityPreset:
    """
    Places the receivers of an arc at equal steps from start_angle_deg to stop_angle_deg, both ends included.
    The angle turns around plane_normal from reference_direction.
    """

    center = _finite_vector3(center_m, "center_m")
    radius = _radius(radius_m)
    axis = _unit_vector(plane_normal, "plane_normal")
    e1, e2 = _in_plane_basis(axis, reference_direction, "reference_direction")
    (count,) = _counts(samples, 1, "arc")
    if count < 2:
        raise DirectivityPresetError(
            "arc samples must be at least 2, "
            f"got {count}."
        )
    start = float(start_angle_deg)
    stop = float(stop_angle_deg)
    if not (np.isfinite(start) and np.isfinite(stop)):
        raise DirectivityPresetError(
            "angular_span_deg start and stop "
            "must be finite."
        )
    span = stop - start
    if span == 0.0:
        raise DirectivityPresetError(
            "angular_span_deg spans zero "
            f"degrees, from {start} to {stop}."
        )
    if abs(span) == 360.0:
        raise DirectivityPresetError(
            "angular_span_deg spans a full "
            "turn of 360 degrees."
        )
    if abs(span) > 360.0:
        raise DirectivityPresetError(
            "angular_span_deg spans "
            f"{span} degrees, more than a full turn."
        )
    angles = np.linspace(start, stop, count, dtype=np.float64)
    points = _ring_points(center, radius, e1, e2, angles)
    return DirectivityPreset(
        kind="arc",
        center_m=center,
        radius_m=radius,
        reference_direction=e1,
        samples=(count,),
        points=points,
        angles_deg=angles,
        plane_normal=axis,
        start_angle_deg=start,
        stop_angle_deg=stop,
    )


def build_circle_preset(
    *,
    center_m,
    radius_m,
    plane_normal=(0.0, 0.0, 1.0),
    reference_direction=(1.0, 0.0, 0.0),
    samples,
) -> DirectivityPreset:
    """
    Places the receivers of a full circle at equal steps without repeating the first receiver.
    """

    center = _finite_vector3(center_m, "center_m")
    radius = _radius(radius_m)
    axis = _unit_vector(plane_normal, "plane_normal")
    e1, e2 = _in_plane_basis(axis, reference_direction, "reference_direction")
    (count,) = _counts(samples, 1, "circle")
    if count < 3:
        raise DirectivityPresetError(
            "circle samples must be at least 3, "
            f"got {count}."
        )
    angles = np.arange(count, dtype=np.float64) * (360.0 / float(count))
    points = _ring_points(center, radius, e1, e2, angles)
    return DirectivityPreset(
        kind="circle",
        center_m=center,
        radius_m=radius,
        reference_direction=e1,
        samples=(count,),
        points=points,
        angles_deg=angles,
        plane_normal=axis,
        start_angle_deg=0.0,
        stop_angle_deg=360.0 - 360.0 / float(count),
    )


def build_hemisphere_preset(
    *,
    center_m,
    radius_m,
    polar_axis=(0.0, 0.0, 1.0),
    reference_direction=(1.0, 0.0, 0.0),
    samples,
) -> DirectivityPreset:
    """
    Places the receivers of a hemisphere on rings of equal polar angle around polar_axis.
    The pole has one receiver.
    Each of the other rings has n_azimuth receivers.
    """

    center = _finite_vector3(center_m, "center_m")
    radius = _radius(radius_m)
    axis = _unit_vector(polar_axis, "polar_axis")
    e1, e2 = _in_plane_basis(axis, reference_direction, "reference_direction")
    n_polar, n_azimuth = _counts(samples, 2, "hemisphere")
    if n_polar < 2:
        raise DirectivityPresetError(
            "hemisphere polar count samples[0] "
            f"must be at least 2, got {n_polar}."
        )
    if n_azimuth < 3:
        raise DirectivityPresetError(
            "hemisphere azimuth count samples[1] "
            f"must be at least 3, got {n_azimuth}."
        )
    polar = np.linspace(0.0, 90.0, n_polar, dtype=np.float64)
    azimuth = np.arange(n_azimuth, dtype=np.float64) * (
        360.0 / float(n_azimuth)
    )
    polar_column = [np.float64(0.0)]
    azimuth_column = [np.float64(0.0)]
    rows = [np.ascontiguousarray(center + radius * axis)]
    for theta in polar[1:]:
        radians = np.deg2rad(theta)
        cap = float(np.cos(radians)) * axis
        ring_radius = float(np.sin(radians))
        for phi in azimuth:
            phi_radians = np.deg2rad(phi)
            direction = cap + ring_radius * (
                float(np.cos(phi_radians)) * e1
                + float(np.sin(phi_radians)) * e2
            )
            rows.append(center + radius * direction)
            polar_column.append(np.float64(theta))
            azimuth_column.append(np.float64(phi))
    points = np.ascontiguousarray(np.asarray(rows, dtype=np.float64))
    return DirectivityPreset(
        kind="hemisphere",
        center_m=center,
        radius_m=radius,
        reference_direction=e1,
        samples=(n_polar, n_azimuth),
        points=points,
        angles_deg=np.ascontiguousarray(
            np.asarray(azimuth_column, dtype=np.float64)
        ),
        polar_axis=axis,
        polar_angles_deg=np.ascontiguousarray(
            np.asarray(polar_column, dtype=np.float64)
        ),
    )


def _ring_points(
    center: Array,
    radius: float,
    e1: Array,
    e2: Array,
    angles_deg: Array,
) -> Array:
    radians = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    offsets = (
        np.cos(radians)[:, None] * e1[None, :]
        + np.sin(radians)[:, None] * e2[None, :]
    )
    return np.ascontiguousarray(center[None, :] + radius * offsets)


def build_directivity_preset(item) -> DirectivityPreset:
    """
    Builds the preset of a receiver.directivity block.
    """

    kind = str(getattr(item, "kind", ""))
    if kind == "arc":
        span = item.angular_span_deg
        return build_arc_preset(
            center_m=item.center_m,
            radius_m=item.radius_m,
            plane_normal=item.plane_normal,
            reference_direction=item.reference_direction,
            start_angle_deg=span[0],
            stop_angle_deg=span[1],
            samples=item.samples,
        )
    if kind == "circle":
        return build_circle_preset(
            center_m=item.center_m,
            radius_m=item.radius_m,
            plane_normal=item.plane_normal,
            reference_direction=item.reference_direction,
            samples=item.samples,
        )
    if kind == "hemisphere":
        return build_hemisphere_preset(
            center_m=item.center_m,
            radius_m=item.radius_m,
            polar_axis=item.polar_axis,
            reference_direction=item.reference_direction,
            samples=item.samples,
        )
    raise DirectivityPresetError(
        f"'{kind}' is not a preset receiver "
        f"kind, expected one of {', '.join(PRESET_KINDS)}."
    )


def preset_metadata(preset: DirectivityPreset) -> dict[str, object]:
    """
    Returns the preset geometry as named arrays for the output files.
    """

    metadata: dict[str, object] = {
        "preset_kind": preset.kind,
        "center_m": np.asarray(preset.center_m, dtype=np.float64),
        "radius_m": np.float64(preset.radius_m),
        "reference_direction": np.asarray(
            preset.reference_direction, dtype=np.float64
        ),
        "samples": np.asarray(preset.samples, dtype=np.int64),
        "point_count": np.int64(preset.point_count),
    }
    if preset.plane_normal is not None:
        metadata["plane_normal"] = np.asarray(
            preset.plane_normal, dtype=np.float64
        )
    if preset.polar_axis is not None:
        metadata["polar_axis"] = np.asarray(preset.polar_axis, dtype=np.float64)
        metadata["angular_resolution"] = HEMISPHERE_RESOLUTION_NOTE
    if preset.start_angle_deg is not None:
        metadata["start_angle_deg"] = np.float64(preset.start_angle_deg)
        metadata["stop_angle_deg"] = np.float64(preset.stop_angle_deg)
    return metadata


def format_preset_log_line(preset: DirectivityPreset, name: str) -> str:
    """
    Returns one log line with the full geometry of a preset.
    """

    center = ", ".join(f"{value:.9g}" for value in preset.center_m)
    axis = ", ".join(f"{value:.9g}" for value in preset.axis)
    reference = ", ".join(
        f"{value:.9g}" for value in preset.reference_direction
    )
    axis_name = "plane_normal" if preset.polar_axis is None else "polar_axis"
    if preset.kind == "hemisphere":
        extent = (
            f"polar 0..90 deg x azimuth 0..360 deg, samples "
            f"{preset.samples[0]}x{preset.samples[1]} "
            f"({HEMISPHERE_RESOLUTION_NOTE})"
        )
    else:
        extent = (
            f"angles {preset.start_angle_deg:.9g}..{preset.stop_angle_deg:.9g} "
            f"deg, samples {preset.samples[0]}"
        )
    return (
        f"[aconeko] directivity preset '{name}' kind={preset.kind}: "
        f"center_m=[{center}] radius_m={preset.radius_m:.9g} "
        f"{axis_name}=[{axis}] reference_direction=[{reference}] "
        f"{extent}, {preset.point_count} receivers."
    )
