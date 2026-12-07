"""
Writes a small mock volume source to an ADIOS2 BP file.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from aconeko.interpolation.contract import (
    CONTRACT_MAJOR,
    CONTRACT_MINOR,
    CONTRACT_NAME,
    DERIVATIVE_LOCUS,
    FORMULATIONS,
    LAYOUT_ORDER,
    LIGHTHILL,
    ONE_POINT,
    PCWE_NONCONVECTIVE,
    REGION_BOX,
    REGION_POLICY,
    REGION_SPHERE,
    SPECTRAL_CONTRACT_MINOR,
    STATIC_ELEMENT_VARIABLES,
    STATIC_METADATA_VARIABLES,
    VolumeDynamicRecord,
    VolumeEndRecord,
    VolumeRecordHeader,
    VolumeSetupRecord,
    VolumeSourceAttributes,
    VolumeStaticData,
    canonical_nan_array,
    combined_window_value,
    element_crc64,
    mesh_fingerprint,
    region_window_values,
    required_features,
    window_fingerprint,
)


# Number of dynamic steps, source timestep and time of the first step
DEFAULT_STEPS = 4
SOURCE_DT = 0.03125
TIME_ORIGIN = 0.125


def _gll4() -> tuple[np.ndarray, np.ndarray]:
    """
    Nodes and weights of the four-point GLL rule.
    """
    nodes = np.asarray(
        (-1.0, -1.0 / np.sqrt(5.0), 1.0 / np.sqrt(5.0), 1.0),
        dtype=np.float64,
    )
    weights = np.asarray((1.0 / 6.0, 5.0 / 6.0, 5.0 / 6.0, 1.0 / 6.0))
    return nodes, weights


def _physical_weights(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """
    Computes the quadrature weights times the Jacobian determinant of an element.
    """
    jacobian = np.empty(x.shape + (3, 3), dtype=np.float64)
    for row, coordinate in enumerate((x, y, z)):
        for column, tensor_axis in enumerate((2, 1, 0)):
            jacobian[..., row, column] = np.gradient(
                coordinate, nodes, axis=tensor_axis
            )
    determinant = np.linalg.det(jacobian)
    tensor_weights = (
        weights[:, None, None] * weights[None, :, None] * weights[None, None, :]
    )
    result = tensor_weights * determinant
    # Weights must be finite and positive
    if not np.all(np.isfinite(result)) or np.any(result <= 0.0):
        raise AssertionError("mock element does not have positive physical weights")
    return np.ascontiguousarray(result, dtype=np.float64)


def spectral_static() -> VolumeStaticData:
    """
    Two spectral elements of 4 x 4 x 4 points, each in its own box region.
    """

    nodes, weights = _gll4()
    reference_z, reference_y, reference_x = np.meshgrid(
        nodes, nodes, nodes, indexing="ij"
    )
    # Elements centered at -4 and 4 on the x axis
    elements = []
    for center in (-4.0, 4.0):
        element_x = center + reference_x
        element_y = reference_y.copy()
        element_z = reference_z.copy()
        elements.append(
            (element_x, element_y, element_z, _physical_weights(element_x, element_y, element_z, nodes, weights))
        )
    x, y, z, w_jacobian = (
        np.ascontiguousarray(np.stack([item[axis] for item in elements]), dtype=np.float64)
        for axis in range(4)
    )
    # element_gid 100 and 200, point_gid in array order
    element_gid = np.asarray((100, 200), dtype=np.int64)
    point_gid = np.arange(x.size, dtype=np.int64).reshape(x.shape)

    # Box regions 10 and 20, one element each
    placeholder = VolumeStaticData(
        element_gid=element_gid,
        point_gid=np.ascontiguousarray(point_gid),
        x=x,
        y=y,
        z=z,
        w_jacobian=w_jacobian,
        window_value=np.zeros_like(x),
        region_type=np.asarray((REGION_BOX, REGION_BOX), dtype=np.int32),
        region_id=np.asarray((10, 20), dtype=np.int32),
        box_min=np.asarray(((-5.0, -1.0, -1.0), (3.0, -1.0, -1.0)), dtype=np.float64),
        box_max=np.asarray(((-3.0, 1.0, 1.0), (5.0, 1.0, 1.0)), dtype=np.float64),
        sphere_center=canonical_nan_array((2, 3)),
        sphere_radius=canonical_nan_array((2,)),
        window_core=np.zeros((2, 3), dtype=np.float64),
        window_width=np.ones((2, 3), dtype=np.float64),
        region_element_offsets=np.asarray((0, 1, 2), dtype=np.int64),
        region_element_gid=np.asarray((100, 200), dtype=np.int64),
        derivative_stencil_layers=np.zeros(3, dtype=np.int32),
    )
    # window_value of the box regions at the GLL points
    window = combined_window_value(region_window_values(placeholder))
    return replace(placeholder, window_value=np.ascontiguousarray(window))


def one_point_static() -> VolumeStaticData:
    """
    Four finite-volume cells on the x axis in two regions.
    """

    # Cells 1000 and 1001 in the box, 2000 and 2001 in the sphere
    centroids = np.asarray(
        (
            (-4.25, 0.0, 0.0),
            (-3.75, 0.0, 0.0),
            (3.75, 0.0, 0.0),
            (4.25, 0.0, 0.0),
        ),
        dtype=np.float64,
    )
    volumes = np.asarray((0.5, 0.5, 1.25, 1.25), dtype=np.float64)
    tensor_shape = (centroids.shape[0], 1, 1, 1)
    element_gid = np.asarray((1000, 1001, 2000, 2001), dtype=np.int64)

    # box_min, box_max and sphere_center stay NaN where unused
    nan_rows = canonical_nan_array((2, 3))
    nan_radius = canonical_nan_array((2,))
    box_min = nan_rows.copy()
    box_max = nan_rows.copy()
    sphere_centers = nan_rows.copy()
    sphere_radius = nan_radius.copy()
    box_min[0] = (-5.0, -1.0, -1.0)
    box_max[0] = (-3.0, 1.0, 1.0)
    sphere_centers[1] = (4.0, 0.0, 0.0)
    sphere_radius[1] = 1.0

    placeholder = VolumeStaticData(
        element_gid=element_gid,
        point_gid=element_gid.reshape(tensor_shape).copy(),
        x=np.ascontiguousarray(centroids[:, 0].reshape(tensor_shape)),
        y=np.ascontiguousarray(centroids[:, 1].reshape(tensor_shape)),
        z=np.ascontiguousarray(centroids[:, 2].reshape(tensor_shape)),
        w_jacobian=np.ascontiguousarray(volumes.reshape(tensor_shape)),
        window_value=np.zeros(tensor_shape, dtype=np.float64),
        region_type=np.asarray((REGION_BOX, REGION_SPHERE), dtype=np.int32),
        region_id=np.asarray((10, 20), dtype=np.int32),
        box_min=np.ascontiguousarray(box_min),
        box_max=np.ascontiguousarray(box_max),
        sphere_center=np.ascontiguousarray(sphere_centers),
        sphere_radius=np.ascontiguousarray(sphere_radius),
        window_core=np.asarray(
            ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), dtype=np.float64
        ),
        window_width=np.asarray(
            ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), dtype=np.float64
        ),
        region_element_offsets=np.asarray((0, 2, 4), dtype=np.int64),
        region_element_gid=element_gid.copy(),
        derivative_stencil_layers=np.zeros(3, dtype=np.int32),
    )
    window = combined_window_value(region_window_values(placeholder))
    return replace(placeholder, window_value=np.ascontiguousarray(window))


def _attributes(
    static: VolumeStaticData,
    *,
    source_kind: str,
    expected_dynamic_steps: int,
    one_point: bool,
) -> VolumeSourceAttributes:
    """
    BP file attributes for neko elements or openfoam cells.
    """
    formulation = FORMULATIONS[source_kind]
    # lx, ly, lz and nel from the shape of x
    lx = int(static.x.shape[-1])
    ly = int(static.x.shape[-2])
    lz = int(static.x.shape[-3])
    nel = int(static.x.shape[0])
    return VolumeSourceAttributes(
        contract_name=CONTRACT_NAME,
        contract_major=CONTRACT_MAJOR,
        contract_minor=CONTRACT_MINOR if one_point else SPECTRAL_CONTRACT_MINOR,
        minimum_consumer_minor=1 if one_point else 0,
        required_features=required_features(source_kind),
        producer_kind="openfoam" if one_point else "neko",
        source_kind=source_kind,
        equation_form=formulation.equation_form,
        unknown_kind=formulation.unknown_kind,
        source_units=formulation.source_units,
        derivative_locus=DERIVATIVE_LOCUS,
        window_application=formulation.window_application,
        window_fingerprint=window_fingerprint(static),
        expected_dynamic_steps=int(expected_dynamic_steps),
        source_dt=SOURCE_DT,
        time_origin=TIME_ORIGIN,
        fixed_dt_tolerance=1.0e-13,
        producer_rank_count=1,
        spatial_dimension=3,
        float_type="float64",
        nel_global=nel,
        lx=lx,
        ly=ly,
        lz=lz,
        nq_global=nel * lx * ly * lz,
        layout_order=LAYOUT_ORDER,
        mesh_fingerprint=mesh_fingerprint(static, lx, ly, lz),
        region_count=2,
        region_policy=REGION_POLICY,
        rho0=1.225,
        c0=343.0,
        derivative_scheme=(
            (
                "openfoam_fvc_div"
                if one_point
                else "conservative_gll_tensor_divergence"
            )
            if source_kind == LIGHTHILL
            else "none"
        ),
        temporal_derivative_scheme=(
            "none" if source_kind == LIGHTHILL else "fixed_cadence_centered_difference"
        ),
        element_type=ONE_POINT if one_point else None,
    )


def _one_point_dynamic_record(
    attributes: VolumeSourceAttributes,
    static: VolumeStaticData,
    sequence_index: int,
    *,
    gradients: bool,
) -> VolumeDynamicRecord:
    """
    Dynamic record of the cells for step sequence_index.
    """

    # Amplitude rises by one eighth per step
    amplitude = np.float64(sequence_index + 1) / np.float64(8.0)
    # x relative to -4 for cells below 2000, else to 4
    region_center_x = np.where(static.element_gid < 2000, -4.0, 4.0).reshape(
        (-1, 1, 1, 1)
    )
    local_x = static.x - region_center_x
    local_y = static.y
    local_z = static.z

    gradient_values: dict[str, np.ndarray] = {}
    # Lighthill source linear in local_x, h along the local position
    if attributes.source_kind == LIGHTHILL:
        source = amplitude * local_x * static.window_value
        lighthill_h = amplitude * static.window_value[..., None] * np.stack(
            (local_x, local_y, local_z), axis=-1
        )
        if gradients:
            basis = amplitude * np.eye(3, dtype=np.float64)
            gradient_values = {
                "source_gradient": np.tile(
                    np.asarray((amplitude, 0.0, 0.0), dtype=np.float64),
                    (attributes.nel_global, 1),
                ),
                "lighthill_h_x_gradient": np.tile(
                    basis[0], (attributes.nel_global, 1)
                ),
                "lighthill_h_y_gradient": np.tile(
                    basis[1], (attributes.nel_global, 1)
                ),
                "lighthill_h_z_gradient": np.tile(
                    basis[2], (attributes.nel_global, 1)
                ),
            }
    else:
        source = amplitude * (1.0 + 0.125 * local_x) * static.window_value
        lighthill_h = None
        if gradients:
            gradient_values = {
                "source_gradient": np.tile(
                    np.asarray((0.125 * amplitude, 0.0, 0.0), dtype=np.float64),
                    (attributes.nel_global, 1),
                )
            }

    source = np.ascontiguousarray(source, dtype=np.float64)
    # One quadrature point per cell, w_jacobian is its volume
    element_integral_source = (
        static.w_jacobian[:, 0, 0, 0] * source[:, 0, 0, 0]
    )
    element_integral_h = None
    if lighthill_h is not None:
        lighthill_h = np.ascontiguousarray(lighthill_h, dtype=np.float64)
        element_integral_h = (
            static.w_jacobian[:, 0, 0, 0, None]
            * lighthill_h[:, 0, 0, 0, :]
        )
    gradient_values = {
        name: np.ascontiguousarray(value, dtype=np.float64)
        for name, value in gradient_values.items()
    }
    # element_crc64 over source, integrals and gradients
    checksums = element_crc64(
        attributes.source_kind,
        source,
        element_integral_source,
        lighthill_h=lighthill_h,
        element_integral_h=element_integral_h,
        **gradient_values,
    )
    # present_variables of the step
    present = {
        "step_int",
        "step_real",
        "source",
        "element_integral_source",
        "element_crc64",
        *gradient_values,
    }
    if attributes.source_kind == LIGHTHILL:
        present.update(("lighthill_h", "element_integral_h"))
    return VolumeDynamicRecord(
        header=VolumeRecordHeader(
            record_kind=1,
            sequence_index=sequence_index,
            producer_step=10 + 2 * sequence_index,
            time=attributes.time_origin + sequence_index * attributes.source_dt,
            source_dt=attributes.source_dt,
        ),
        source=source,
        lighthill_h=lighthill_h,
        element_integral_source=np.ascontiguousarray(element_integral_source),
        element_integral_h=(
            None
            if element_integral_h is None
            else np.ascontiguousarray(element_integral_h)
        ),
        element_crc64=np.ascontiguousarray(checksums),
        present_variables=frozenset(present),
        **gradient_values,
    )


def _dynamic_record(
    attributes: VolumeSourceAttributes,
    static: VolumeStaticData,
    sequence_index: int,
    *,
    gradients: bool = False,
) -> VolumeDynamicRecord:
    """
    Dynamic record of one step, for spectral elements unless element_type is ONE_POINT.
    """
    if attributes.element_type == ONE_POINT:
        return _one_point_dynamic_record(
            attributes,
            static,
            sequence_index,
            gradients=gradients,
        )
    if gradients:
        raise ValueError("gradient emission requires one_point elements")
    amplitude = np.float64(sequence_index + 1) / np.float64(8.0)
    # local_x of element 0 shifted by 4, element 1 by -4
    local_x = np.empty_like(static.x)
    local_y = np.empty_like(static.y)
    local_z = np.empty_like(static.z)
    local_x[0] = static.x[0] + 4.0
    local_y[0] = static.y[0]
    local_z[0] = static.z[0]
    local_x[1] = static.x[1] - 4.0
    local_y[1] = static.y[1]
    local_z[1] = static.z[1]

    if attributes.source_kind == LIGHTHILL:
        source = amplitude * local_x * static.window_value
        lighthill_h = amplitude * static.window_value[..., None] * np.stack(
            (local_x, local_y, local_z), axis=-1
        )
    else:
        source = amplitude * (1.0 + 0.125 * local_x) * static.window_value
        lighthill_h = None
    source = np.ascontiguousarray(source, dtype=np.float64)
    # Sum of w_jacobian times source over each element
    element_integral_source = np.sum(
        (static.w_jacobian * source).reshape(attributes.nel_global, -1),
        axis=1,
        dtype=np.float64,
    )
    element_integral_h = None
    if lighthill_h is not None:
        lighthill_h = np.ascontiguousarray(lighthill_h, dtype=np.float64)
        element_integral_h = np.sum(
            (static.w_jacobian[..., None] * lighthill_h).reshape(
                attributes.nel_global, -1, 3
            ),
            axis=1,
            dtype=np.float64,
        )
    checksums = element_crc64(
        attributes.source_kind,
        source,
        element_integral_source,
        lighthill_h=lighthill_h,
        element_integral_h=element_integral_h,
    )
    present = {
        "step_int",
        "step_real",
        "source",
        "element_integral_source",
        "element_crc64",
    }
    if attributes.source_kind == LIGHTHILL:
        present.update(("lighthill_h", "element_integral_h"))
    return VolumeDynamicRecord(
        header=VolumeRecordHeader(
            record_kind=1,
            sequence_index=sequence_index,
            producer_step=10 + 2 * sequence_index,
            time=attributes.time_origin + sequence_index * attributes.source_dt,
            source_dt=attributes.source_dt,
        ),
        source=source,
        lighthill_h=lighthill_h,
        element_integral_source=np.ascontiguousarray(element_integral_source),
        element_integral_h=(
            None
            if element_integral_h is None
            else np.ascontiguousarray(element_integral_h)
        ),
        element_crc64=np.ascontiguousarray(checksums),
        present_variables=frozenset(present),
    )


def build_mock_source(
    source_kind: str = LIGHTHILL,
    *,
    expected_dynamic_steps: int = DEFAULT_STEPS,
    one_point: bool = False,
    gradients: bool = False,
) -> tuple[VolumeSetupRecord, tuple[VolumeDynamicRecord, ...], VolumeEndRecord]:
    """
    Returns setup, dynamic and END records for a Lighthill or PCWE source.
    """

    if source_kind not in (LIGHTHILL, PCWE_NONCONVECTIVE):
        raise ValueError(f"unsupported source_kind {source_kind!r}")
    if int(expected_dynamic_steps) < 1:
        raise ValueError("expected_dynamic_steps must be positive")
    if gradients and not one_point:
        raise ValueError("gradients require one_point elements")
    static = one_point_static() if one_point else spectral_static()
    attributes = _attributes(
        static,
        source_kind=source_kind,
        expected_dynamic_steps=int(expected_dynamic_steps),
        one_point=bool(one_point),
    )
    setup = VolumeSetupRecord(attributes=attributes, static=static)
    dynamic = tuple(
        _dynamic_record(attributes, static, sequence, gradients=bool(gradients))
        for sequence in range(int(expected_dynamic_steps))
    )
    end = VolumeEndRecord(
        header=VolumeRecordHeader(
            record_kind=2,
            sequence_index=int(expected_dynamic_steps),
            producer_step=-1,
            time=attributes.time_origin
            + int(expected_dynamic_steps) * attributes.source_dt,
            source_dt=attributes.source_dt,
        )
    )
    return setup, dynamic, end


def _attribute_mapping(attributes: VolumeSourceAttributes) -> dict[str, object]:
    """
    Tuples as JSON text, numbers as one-element int64 or float64 arrays.
    """
    mapping: dict[str, object] = {}
    for name, value in attributes.__dict__.items():
        if value is None:
            continue
        if isinstance(value, tuple):
            mapping[name] = json.dumps(list(value), separators=(",", ":"))
        elif isinstance(value, str):
            mapping[name] = value
        elif isinstance(value, (int, np.integer)):
            mapping[name] = np.asarray((value,), dtype=np.int64)
        elif isinstance(value, (float, np.floating)):
            mapping[name] = np.asarray((value,), dtype=np.float64)
        else:
            raise TypeError(f"unsupported attribute type for {name}")
    return mapping


def write_source_file(
    path: str | Path,
    setup: VolumeSetupRecord,
    records: tuple[VolumeDynamicRecord, ...],
    end: VolumeEndRecord,
) -> None:
    """
    Writes the setup step, one step per record and the END step to a BP file.
    """

    import adios2.bindings as adios2

    attributes = setup.attributes
    # BP5 file with the source attributes
    adios = adios2.ADIOS()
    io = adios.DeclareIO("aconeko_volume_source")
    io.SetEngine("BP5")
    for name, value in _attribute_mapping(attributes).items():
        io.DefineAttribute(name, value)

    def define(name: str, sample: np.ndarray):
        shape = list(sample.shape)
        return io.DefineVariable(
            name, sample, shape, [0] * len(shape), shape, adios2.ConstantDims
        )

    def header_rows(header: VolumeRecordHeader) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(
                ((header.record_kind, header.sequence_index, header.producer_step),),
                dtype=np.int64,
            ),
            np.asarray(((header.time, header.source_dt),), dtype=np.float64),
        )

    # Static element and metadata variables
    static_values = {
        name: np.ascontiguousarray(getattr(setup.static, name))
        for name in (*STATIC_ELEMENT_VARIABLES, *STATIC_METADATA_VARIABLES)
    }
    # Dynamic variables, h for Lighthill, gradients if present
    dynamic_names = ["source", "element_integral_source", "element_crc64"]
    if attributes.source_kind == LIGHTHILL:
        dynamic_names += ["lighthill_h", "element_integral_h"]
    dynamic_names += [
        name
        for name in (
            "source_gradient",
            "lighthill_h_x_gradient",
            "lighthill_h_y_gradient",
            "lighthill_h_z_gradient",
        )
        if getattr(records[0], name) is not None
    ]
    end_int, end_real = header_rows(end.header)
    variables = {name: define(name, value) for name, value in static_values.items()}
    variables["step_int"] = define("step_int", end_int)
    variables["step_real"] = define("step_real", end_real)
    for name in dynamic_names:
        variables[name] = define(name, np.ascontiguousarray(getattr(records[0], name)))

    # Setup step, dynamic steps, then the END step
    engine = io.Open(str(path), adios2.Mode.Write)
    try:
        engine.BeginStep()
        for name, value in static_values.items():
            engine.Put(variables[name], value, adios2.Mode.Sync)
        engine.EndStep()
        for record in records:
            step_int, step_real = header_rows(record.header)
            engine.BeginStep()
            engine.Put(variables["step_int"], step_int, adios2.Mode.Sync)
            engine.Put(variables["step_real"], step_real, adios2.Mode.Sync)
            for name in dynamic_names:
                engine.Put(
                    variables[name],
                    np.ascontiguousarray(getattr(record, name)),
                    adios2.Mode.Sync,
                )
            engine.EndStep()
        engine.BeginStep()
        engine.Put(variables["step_int"], end_int, adios2.Mode.Sync)
        engine.Put(variables["step_real"], end_real, adios2.Mode.Sync)
        engine.EndStep()
    finally:
        engine.Close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write a small mock aconeko.volume_source BP file.")
    parser.add_argument("output", type=Path, help="BP file to write")
    parser.add_argument(
        "--source-kind",
        choices=(LIGHTHILL, PCWE_NONCONVECTIVE),
        default=LIGHTHILL,
    )
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS, help="Number of dynamic records")
    parser.add_argument(
        "--one-point",
        action="store_true",
        help="Write finite-volume cells instead of spectral elements",
    )
    parser.add_argument(
        "--gradients",
        action="store_true",
        help="Add the cell gradients",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.steps < 1:
        raise SystemExit("--steps must be positive")
    if args.gradients and not args.one_point:
        raise SystemExit("--gradients requires --one-point")
    if args.output.exists():
        raise SystemExit(f"{args.output} exists. Remove it first")
    setup, records, end = build_mock_source(
        args.source_kind,
        expected_dynamic_steps=args.steps,
        one_point=args.one_point,
        gradients=args.gradients,
    )
    write_source_file(args.output, setup, records, end)
    print(f"wrote {args.output}: {args.source_kind}, {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
