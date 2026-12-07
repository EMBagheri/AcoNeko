"""
Command aconeko-interpolate, from the source BP file to the nodal loads in a CFS HDF5 file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from .case import DEFAULT_INTEGRAL_FLOOR, CaseError, load_case
from .contract import LIGHTHILL, PCWE_NONCONVECTIVE, VolumeSourceContractError
from .engine import InterpolationConfig, Interpolator
from .errors import InterpolationError
from .gates import EPS_FACTOR
from .mesh import GENERATED_REGIONS, generate_structured_mesh, read_cfs_mesh
from .reader import SourceFileReader
from .writer import H_LOAD, SOURCE_DENSITY, SOURCE_LOAD, CfsSourceFile


UNITS = {
    LIGHTHILL: {SOURCE_LOAD: "Pa*m", SOURCE_DENSITY: "Pa/m^2", H_LOAD: "Pa*m^2"},
    PCWE_NONCONVECTIVE: {SOURCE_LOAD: "m^3/s", SOURCE_DENSITY: "1/s"},
}
CHECKS = {
    "filtered-element-integral": "filtered fields summed over each element against their element integrals",
    "per-cell-per-zone-mapping": "integral of each acoustic cell and region",
    "zone-reconstruction": "region loads added up against the total load",
    "native-crighton-mass": "zero source integral at the CFD points",
    "native-crighton-momentum": "zero lighthill_h integral at the CFD points",
    "native-crighton-region-mass": "zero source integral of each region at the CFD points",
    "native-crighton-region-momentum": "zero lighthill_h integral of each region at the CFD points",
    "mapped-crighton-mass": "zero source integral at the acoustic points",
    "mapped-crighton-momentum": "zero lighthill_h integral at the acoustic points",
    "mapped-crighton-region-mass": "zero source integral of each region at the acoustic points",
    "mapped-crighton-region-momentum": "zero lighthill_h integral of each region at the acoustic points",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aconeko-interpolate",
        description=(
            "Interpolate ADIOS2 BP volume sources conservatively "
            "onto an OpenCFS acoustic mesh."
        ),
    )
    parser.add_argument("case", type=Path, help="Case file (YAML)")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing output file"
    )
    return parser


def _run(case_path: Path, overwrite: bool) -> None:
    case = load_case(case_path)
    # Acoustic mesh from the CFS file or generated
    if case.mesh_file is not None:
        mesh = read_cfs_mesh(case.mesh_file)
    else:
        mesh = generate_structured_mesh(case.structured_mesh)
    print(f"acoustic mesh: {mesh.n_nodes} nodes, {mesh.n_cells} cells, regions {[name for name, _, _ in mesh.regions]}")
    with SourceFileReader(case.source) as reader:
        attributes, static = reader.read_setup()
        if attributes.source_kind != LIGHTHILL and case.h_integral_floor is not None:
            raise CaseError("interpolation.h_integral_floor applies to Lighthill sources only.")
        config = InterpolationConfig(
            quadrature_orders=case.quadrature_orders,
            projection=case.projection,
            source_integral_floor=case.source_integral_floor,
            h_integral_floor=(
                DEFAULT_INTEGRAL_FLOOR if case.h_integral_floor is None else case.h_integral_floor
            ),
            resampling=case.resampling,
            fade_in_s=case.fade_in_s,
        )
        interpolator = Interpolator(attributes, static, mesh, config)
        # Regions with loaded cells
        loaded = [
            name for name, cells, _ in mesh.regions if np.any(interpolator.source_cells[cells - 1])
        ]
        if case.mesh_file is None and loaded != [GENERATED_REGIONS[0]]:
            raise CaseError(
                f"the windowed source reaches {loaded}, enlarge source_min_m and "
                f"source_max_m to fit it in {GENERATED_REGIONS[0]}."
            )
        print(
            f"source: {attributes.source_kind}, {attributes.resolved_element_type} elements, "
            f"{attributes.nel_global} elements, {attributes.expected_dynamic_steps} records, "
            f"dt {attributes.source_dt:.9g} s"
        )
        if interpolator.fir is None:
            print("time: 1:1, no filter")
        else:
            fir = interpolator.fir
            print(
                f"time: L/M {fir.up}/{fir.down}, {len(fir.coefficients)} FIR taps, "
                f"passband {fir.passband_hz:.6g} Hz, stopband "
                f"{fir.measured_stopband_db:.4g} dB, ripple {fir.passband_ripple_db:.3g} dB"
            )
        print(
            f"output: {interpolator.output_count} acoustic steps of {interpolator.acoustic_dt:.9g} s "
            f"from t = {interpolator.first_output_time:.9g} s"
        )
        writer = CfsSourceFile(
            case.output,
            mesh,
            mesh_file=case.mesh_file,
            units=UNITS[attributes.source_kind],
            overwrite=overwrite,
        )
        try:
            # Interpolate and write every acoustic step
            for step in interpolator.run(reader.records()):
                writer.add(
                    step.time,
                    step.nodal_load,
                    order=step.quadrature_order,
                    native_sum=step.native_sum,
                    h_load=step.h_load,
                )
            writer.close()
            # Reread the written file
            check = writer.verify()
        except BaseException:
            writer.abort()
            raise
    print(
        f"wrote {case.output}: {check['steps']} steps, largest relative nodal-sum residual "
        f"{check['max_relative_nodal_sum_residual']:.3g}, loads on the regions {loaded}"
    )
    if len(loaded) > 1:
        print(
            "note: OpenCFS adds the rhsValues of regions that share nodes"
        )
    print(
        f"quadrature order {interpolator.selected_quadrature_order}, "
        f"largest correction ratio {interpolator.maximum_correction_ratio:.3g}"
    )
    print(f"largest relative error of each check, limit {EPS_FACTOR:.3g}:")
    for name, label in CHECKS.items():
        if name in interpolator.maximum_normalized_residual:
            print(f"  {label}: {interpolator.maximum_normalized_residual[name]:.3g}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from ..mpi_utils import MPI

    if MPI is not None and MPI.COMM_WORLD.Get_size() > 1:
        print("aconeko-interpolate: error: runs on one process, start it without mpirun", file=sys.stderr)
        return 2
    try:
        _run(args.case, args.overwrite)
    except (
        CaseError,
        InterpolationError,
        VolumeSourceContractError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
    ) as exc:
        print(f"aconeko-interpolate: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
