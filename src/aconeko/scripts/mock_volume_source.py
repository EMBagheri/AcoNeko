"""
Writes a small mock volume source to an ADIOS2 BP file.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from aconeko.interpolation.data import (
    DERIVATIVE_LOCUS,
    DYNAMIC_COMMON_VARIABLES,
    FORMAT_MAJOR,
    FORMAT_MINOR,
    FORMAT_NAME,
    FORMULATIONS,
    LAYOUT_ORDER,
    LIGHTHILL,
    LIGHTHILL_VARIABLES,
    ONE_POINT,
    REGION_BOX,
    REGION_POLICY,
    REGION_SPHERE,
    SOURCE_KINDS,
    SPECTRAL_FORMAT_MINOR,
    STATIC_ELEMENT_VARIABLES,
    STATIC_METADATA_VARIABLES,
    VolumeDynamicRecord,
    VolumeEndRecord,
    VolumeRecordHeader,
    VolumeSetupRecord,
    VolumeSourceAttributes,
    VolumeStaticData,
    gradient_variables,
    required_features,
)
from aconeko.interpolation.source_checks import canonical_nan_array, element_crc64, mesh_fingerprint, window_fingerprint
from aconeko.interpolation.windows import combined_window_value, region_window_values


# Number of dynamic steps, source timestep and time of the first step
DEFAULT_STEPS = 4
SOURCE_DT = 0.03125
TIME_ORIGIN = 0.125


def spectral_static() -> VolumeStaticData:
    """
    Two spectral elements of 4 x 4 x 4 points, each in its own box region.
    """

    # Nodes and weights of the four-point GLL rule
    nodes = np.asarray((-1.0, -1.0 / np.sqrt(5.0), 1.0 / np.sqrt(5.0), 1.0), dtype=np.float64)
    weights = np.asarray((1.0 / 6.0, 5.0 / 6.0, 5.0 / 6.0, 1.0 / 6.0))
    reference_z, reference_y, reference_x = np.meshgrid(nodes, nodes, nodes, indexing="ij")
    tensor_weights = weights[:, None, None] * weights[None, :, None] * weights[None, None, :]
    # Elements centered at -4 and 4 on the x axis
    elements = []
    for center in (-4.0, 4.0):
        element = (center + reference_x, reference_y.copy(), reference_z.copy())
        # Quadrature weights times the Jacobian determinant of the element
        jacobian = np.empty(reference_x.shape + (3, 3), dtype=np.float64)
        for row, coordinate in enumerate(element):
            for column, tensor_axis in enumerate((2, 1, 0)):
                jacobian[..., row, column] = np.gradient(coordinate, nodes, axis=tensor_axis)
        elements.append((*element, tensor_weights * np.linalg.det(jacobian)))
    x, y, z, w_jacobian = (
        np.ascontiguousarray(np.stack([item[axis] for item in elements]), dtype=np.float64)
        for axis in range(4)
    )

    # Box regions 10 and 20, one element each
    placeholder = VolumeStaticData(
        element_gid=np.asarray((100, 200), dtype=np.int64),
        point_gid=np.arange(x.size, dtype=np.int64).reshape(x.shape),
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
    centroids = np.asarray(((-4.25, 0.0, 0.0), (-3.75, 0.0, 0.0), (3.75, 0.0, 0.0), (4.25, 0.0, 0.0)), dtype=np.float64)
    volumes = np.asarray((0.5, 0.5, 1.25, 1.25), dtype=np.float64)
    tensor_shape = (centroids.shape[0], 1, 1, 1)
    element_gid = np.asarray((1000, 1001, 2000, 2001), dtype=np.int64)

    # box_min, box_max and sphere_center stay NaN where unused
    box_min, box_max, sphere_centers = (canonical_nan_array((2, 3)) for _ in range(3))
    sphere_radius = canonical_nan_array((2,))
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
        box_min=box_min,
        box_max=box_max,
        sphere_center=sphere_centers,
        sphere_radius=sphere_radius,
        window_core=np.full((2, 3), 0.5, dtype=np.float64),
        window_width=np.full((2, 3), 0.5, dtype=np.float64),
        region_element_offsets=np.asarray((0, 2, 4), dtype=np.int64),
        region_element_gid=element_gid.copy(),
        derivative_stencil_layers=np.zeros(3, dtype=np.int32),
    )
    window = combined_window_value(region_window_values(placeholder))
    return replace(placeholder, window_value=np.ascontiguousarray(window))


def _attributes(
    static: VolumeStaticData, *, source_kind: str, expected_dynamic_steps: int, one_point: bool
) -> VolumeSourceAttributes:
    """
    BP file attributes for neko elements or openfoam cells.
    """
    formulation = FORMULATIONS[source_kind]
    # lx, ly, lz and nel from the shape of x
    nel, lz, ly, lx = (int(size) for size in static.x.shape)
    if source_kind != LIGHTHILL:
        derivative_scheme = "none"
    else:
        derivative_scheme = "openfoam_fvc_div" if one_point else "conservative_gll_tensor_divergence"
    return VolumeSourceAttributes(
        contract_name=FORMAT_NAME,
        contract_major=FORMAT_MAJOR,
        contract_minor=FORMAT_MINOR if one_point else SPECTRAL_FORMAT_MINOR,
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
        derivative_scheme=derivative_scheme,
        temporal_derivative_scheme="none" if source_kind == LIGHTHILL else "fixed_cadence_centered_difference",
        element_type=ONE_POINT if one_point else None,
    )


def _dynamic_record(
    attributes: VolumeSourceAttributes, static: VolumeStaticData, sequence_index: int, *, gradients: bool
) -> VolumeDynamicRecord:
    """
    Dynamic record of the elements or cells for step sequence_index.
    """

    # Amplitude rises by one eighth per step
    amplitude = np.float64(sequence_index + 1) / np.float64(8.0)
    # x relative to -4 for points below x = 0, else to 4
    local_x = static.x - np.where(static.x < 0.0, -4.0, 4.0)
    nel = attributes.nel_global

    # Lighthill source linear in local_x, h along the local position
    if attributes.source_kind == LIGHTHILL:
        source = amplitude * local_x * static.window_value
        lighthill_h = amplitude * static.window_value[..., None] * np.stack((local_x, static.y, static.z), axis=-1)
        rows = (np.asarray((amplitude, 0.0, 0.0), dtype=np.float64), *(amplitude * np.eye(3, dtype=np.float64)))
    else:
        source = amplitude * (1.0 + 0.125 * local_x) * static.window_value
        lighthill_h = None
        rows = (np.asarray((0.125 * amplitude, 0.0, 0.0), dtype=np.float64),)
    gradient_values = {}
    if gradients:
        gradient_values = {
            name: np.tile(row, (nel, 1)) for name, row in zip(gradient_variables(attributes.source_kind), rows)
        }

    source = np.ascontiguousarray(source, dtype=np.float64)
    # Sum of w_jacobian times source over each element
    element_integral_source = np.sum((static.w_jacobian * source).reshape(nel, -1), axis=1, dtype=np.float64)
    element_integral_h = None
    if lighthill_h is not None:
        lighthill_h = np.ascontiguousarray(lighthill_h, dtype=np.float64)
        element_integral_h = np.sum(
            (static.w_jacobian[..., None] * lighthill_h).reshape(nel, -1, 3), axis=1, dtype=np.float64
        )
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
    present = {*DYNAMIC_COMMON_VARIABLES, *gradient_values}
    if attributes.source_kind == LIGHTHILL:
        present.update(LIGHTHILL_VARIABLES)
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
        element_integral_h=None if element_integral_h is None else np.ascontiguousarray(element_integral_h),
        element_crc64=np.ascontiguousarray(checksums),
        present_variables=frozenset(present),
        **gradient_values,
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

    if source_kind not in SOURCE_KINDS:
        raise ValueError(f"unsupported source_kind {source_kind!r}")
    if int(expected_dynamic_steps) < 1:
        raise ValueError("expected_dynamic_steps must be positive")
    if gradients and not one_point:
        raise ValueError("gradients require one_point elements")
    static = one_point_static() if one_point else spectral_static()
    attributes = _attributes(
        static, source_kind=source_kind, expected_dynamic_steps=int(expected_dynamic_steps), one_point=bool(one_point)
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
            time=attributes.time_origin + int(expected_dynamic_steps) * attributes.source_dt,
            source_dt=attributes.source_dt,
        )
    )
    return setup, dynamic, end


def write_source_file(
    path: str | Path, setup: VolumeSetupRecord, records: tuple[VolumeDynamicRecord, ...], end: VolumeEndRecord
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
    # Tuples as JSON text, numbers as one-element int64 or float64 arrays
    for name, value in attributes.__dict__.items():
        if isinstance(value, tuple):
            value = json.dumps(list(value), separators=(",", ":"))
        elif isinstance(value, (int, np.integer)):
            value = np.asarray((value,), dtype=np.int64)
        elif isinstance(value, (float, np.floating)):
            value = np.asarray((value,), dtype=np.float64)
        if value is not None:
            io.DefineAttribute(name, value)

    def define(name: str, sample: np.ndarray):
        shape = list(sample.shape)
        return io.DefineVariable(name, sample, shape, [0] * len(shape), shape, adios2.ConstantDims)

    def header_rows(header: VolumeRecordHeader) -> tuple[np.ndarray, np.ndarray]:
        step_int = np.asarray(((header.record_kind, header.sequence_index, header.producer_step),), dtype=np.int64)
        return step_int, np.asarray(((header.time, header.source_dt),), dtype=np.float64)

    # Static element and metadata variables
    static_values = {
        name: np.ascontiguousarray(getattr(setup.static, name))
        for name in (*STATIC_ELEMENT_VARIABLES, *STATIC_METADATA_VARIABLES)
    }
    # Dynamic variables, h for Lighthill, gradients if present
    dynamic_names = ["source", "element_integral_source", "element_crc64"]
    if attributes.source_kind == LIGHTHILL:
        dynamic_names += ["lighthill_h", "element_integral_h"]
    if records[0].source_gradient is not None:
        dynamic_names += gradient_variables(attributes.source_kind)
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
        for record in (*records, end):
            step_int, step_real = header_rows(record.header)
            engine.BeginStep()
            engine.Put(variables["step_int"], step_int, adios2.Mode.Sync)
            engine.Put(variables["step_real"], step_real, adios2.Mode.Sync)
            for name in dynamic_names if record is not end else ():
                engine.Put(variables[name], np.ascontiguousarray(getattr(record, name)), adios2.Mode.Sync)
            engine.EndStep()
    finally:
        engine.Close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write a small mock aconeko.volume_source BP file, "
        "by default of spectral elements without gradients."
    )
    parser.add_argument("output", type=Path, help="BP file to write")
    parser.add_argument(
        "--source-kind", choices=SOURCE_KINDS, default=LIGHTHILL, help="Source kind (default is %(default)s)"
    )
    parser.add_argument(
        "--steps", type=int, default=DEFAULT_STEPS, help="Number of dynamic records (default is %(default)s)"
    )
    parser.add_argument(
        "--one-point", action="store_true", help="Write finite-volume cells instead of spectral elements"
    )
    parser.add_argument("--gradients", action="store_true", help="Add the cell gradients")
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
        args.source_kind, expected_dynamic_steps=args.steps, one_point=args.one_point, gradients=args.gradients
    )
    write_source_file(args.output, setup, records, end)
    print(f"wrote {args.output}: {args.source_kind}, {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
