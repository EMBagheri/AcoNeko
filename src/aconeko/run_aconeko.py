"""
Command line run_aconeko for the solver and the tools of the package.
"""

from __future__ import annotations

import argparse
from importlib import import_module
import sys
import traceback
from pathlib import Path

_DESCRIPTION = "Run aconeko from a YAML configuration file."
_YAML_SUFFIXES = frozenset({".yaml", ".yml"})

# Each operation with the module and function that run it, imported only when chosen
OPERATIONS = {
    "solve": "aconeko.run_aconeko:solve_main",
    "xdmf": "aconeko.scripts.create_xdmf:main",
    "wav": "aconeko.scripts.convert_to_wav:main",
    "plot-spectrum": "aconeko.scripts.plot_spectrum:main",
    "plot-csv": "aconeko.scripts.plot_csv:main",
    "concatenate": "aconeko.scripts.concatenate_sources:main",
    "spectral-report": "aconeko.scripts.spectral_report:main",
    "stream-source": "aconeko.scripts.stream_source:main",
    "permeable-stream-source": "aconeko.scripts.permeable_stream_source:main",
    "stream-hdf5-dump": "aconeko.scripts.stream_hdf5_dump:main",
    "interpolate": "aconeko.interpolation.cli:main",
    "volume-source": "aconeko.scripts.mock_volume_source:main",
}


def build_parser():
    """
    Builds the parser of the solver command line.
    """

    parser = argparse.ArgumentParser(
        description=_DESCRIPTION,
        epilog=f"operations: run_aconeko {{{','.join(OPERATIONS)}}} [arguments], each with its own --help",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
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


def solve_main(argv: list[str] | None = None):
    """
    Reads the YAML file, builds the processor and runs it.

    Parameters
    ----------
    argv : list of str, optional
        Arguments of the solver command line (default is sys.argv).

    Returns
    -------
    int
        Exit code, 0 after a run, 1 after an error and 130 after an interrupt.
    """

    # Import the modules of the solver only here
    from .config import ConfigError, ConfigLoader
    from .directivity import write_polar_tables
    from .mpi_utils import require_working_mpi_if_launched
    from .pipeline import AcousticPipelineFactory

    args = build_parser().parse_args(argv)

    try:
        require_working_mpi_if_launched(force_serial=args.serial)
        config = ConfigLoader.load(args.config_file)

        # With --check-config stop after the YAML file is read
        if args.check_config:
            _print_root(f"[aconeko] config OK: {args.config_file}")
            return 0

        factory = AcousticPipelineFactory(config, force_serial=args.serial)
        processor = factory.create_processor()

        # With --dry-run stop before the source data is read
        if args.dry_run:
            _print_root(f"[aconeko] dry run OK: {args.config_file}")
            return 0

        processor.run()
        write_polar_tables(config, processor.output_files, processor.mpi_context)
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


def _load_operation_main(operation: str):
    """
    Imports the main function of one operation.
    """

    module_name, attribute = OPERATIONS[operation].split(":", 1)
    return getattr(import_module(module_name), attribute)


def _looks_like_classic_solve(argv: list[str]) -> bool:
    """
    Returns True if the first argument is an option or looks like a file path.
    """

    if not argv:
        return True

    token = argv[0]
    if token.startswith("-"):
        return True

    path = Path(token)
    return (
        path.exists()
        or path.suffix.lower() in _YAML_SUFFIXES
        or bool(path.suffix)
        or "/" in token
        or token.startswith(("~", "."))
    )


def _unknown_operation(operation: str) -> int:
    valid = ", ".join(OPERATIONS)
    print(
        f"run_aconeko: error: unknown operation {operation!r}\n"
        f"valid operations: {valid}\n"
        "classic solve form: run_aconeko <case.yml>",
        file=sys.stderr,
        flush=True,
    )
    return 2


def main(argv: list[str] | None = None):
    """
    Runs the operation named by the first argument, or the solver for a YAML file.
    """

    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in OPERATIONS:
        operation = arguments[0]
        return _load_operation_main(operation)(arguments[1:])

    if not _looks_like_classic_solve(arguments):
        return _unknown_operation(arguments[0])

    return _load_operation_main("solve")(arguments)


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
