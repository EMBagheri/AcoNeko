"""
Command aconeko-interpolate, from the source BP file to the nodal loads in a CFS HDF5 file.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .config import CaseLoader
from .pipeline import InterpolationPipelineFactory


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


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from ..mpi_utils import MPI

    if MPI is not None and MPI.COMM_WORLD.Get_size() > 1:
        print("aconeko-interpolate: error: runs on one process, start it without mpirun", file=sys.stderr)
        return 2
    try:
        case = CaseLoader.load(args.case)
        InterpolationPipelineFactory(case, overwrite=args.overwrite).create_processor().run()
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        print(f"aconeko-interpolate: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
