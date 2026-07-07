"""
Command line run_aconeko for the solver and the tools of the package.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

_DESCRIPTION = "Run aconeko from a YAML configuration file."


def build_parser():
    """
    Builds the parser of the solver command line.
    """

    parser = argparse.ArgumentParser(description=_DESCRIPTION)
    parser.add_argument(
        "config_file",
        type=Path,
        help="Path to the aconeko YAML configuration file",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Load and validate the YAML file, then exit without running",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the pipeline objects, then exit before processing source data",
    )
    parser.add_argument(
        "--serial",
        action="store_true",
        help=(
            "Disable MPI and run one serial process"
        ),
    )
    parser.add_argument(
        "--show-traceback",
        action="store_true",
        help="Print the full Python traceback on errors",
    )
    return parser


def main(argv: list[str] | None = None):
    """
    Runs the operation named by the first argument, or the solver for a YAML file.
    """

    from .config import ConfigError, ConfigLoader
    from .mpi_utils import require_working_mpi_if_launched
    from .pipeline import AcousticPipelineFactory

    args = build_parser().parse_args(argv)

    try:
        require_working_mpi_if_launched(force_serial=args.serial)
        config = ConfigLoader.load(args.config_file)

        if args.check_config:
            _print_root(f"[aconeko] config OK: {args.config_file}")
            return 0

        factory = AcousticPipelineFactory(config, force_serial=args.serial)
        processor = factory.create_processor()

        if args.dry_run:
            _print_root(f"[aconeko] dry run OK: {args.config_file}")
            return 0

        processor.run()
        return 0

    except (ConfigError, FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        _print_root(f"[aconeko] ERROR: {exc}", file=sys.stderr)
        if args.show_traceback:
            traceback.print_exc()
        _abort_mpi_if_needed()
        return 1
    except KeyboardInterrupt:
        _print_root("[aconeko] interrupted by user", file=sys.stderr)
        _abort_mpi_if_needed()
        return 130


def _print_root(message: str, *, file=None):
    """
    Prints a message on rank 0 only.
    """

    if file is None:
        file = sys.stdout
    if _rank_or_zero() == 0:
        print(message, file=file, flush=True)


def _rank_or_zero():
    """
    Returns the MPI rank of this process, or 0 without MPI.
    """

    try:
        from mpi4py import MPI  

        if MPI.Is_initialized() and not MPI.Is_finalized():
            return int(MPI.COMM_WORLD.Get_rank())
    except Exception:
        pass
    return 0


def _abort_mpi_if_needed():
    """
    Aborts all ranks after an error in a run with more than one rank.
    """

    try:
        from mpi4py import MPI 

        if MPI.Is_initialized() and not MPI.Is_finalized():
            comm = MPI.COMM_WORLD
            if comm.Get_size() > 1:
                comm.Abort(1)
    except Exception:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
