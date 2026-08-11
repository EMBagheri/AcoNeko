#!/usr/bin/env python3
"""
Starts the CSV plotting GUI or exports a plot state as a figure.
"""

from __future__ import annotations

import argparse
from pathlib import Path


_EXPORT_FORMATS = ("pdf", "png", "svg", "eps")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="plot_csv",
        description=(
            "Open an interactive GUI for plotting CSV data."
        ),
    )
    parser.add_argument(
        "--state",
        type=Path,
        help="Load this plot_csv JSON state immediately without file choosers",
    )
    exports = parser.add_mutually_exclusive_group()
    for output_format in _EXPORT_FORMATS:
        exports.add_argument(
            f"--{output_format}",
            nargs="?",
            const="",
            metavar="FILE",
            help=(
                f"Render the state as {output_format.upper()} and quit "
                f"(default FILE is the state name with .{output_format})"
            ),
        )
    return parser


def resolve_export_request(args):
    """
    Returns the format and path of the requested export, or None.
    """

    selected = [
        (output_format, getattr(args, output_format))
        for output_format in _EXPORT_FORMATS
        if getattr(args, output_format) is not None
    ]
    if not selected:
        return None
    if args.state is None:
        raise SystemExit("plot_csv export options require --state")

    output_format, raw_path = selected[0]
    expected_suffix = f".{output_format}"
    # Default name: the state file with the new suffix
    if raw_path == "":
        output_path = args.state.with_suffix(expected_suffix)
    else:
        output_path = Path(raw_path)
        lower_name = output_path.name.lower()
        known_suffix = next(
            (f".{candidate}" for candidate in _EXPORT_FORMATS
             if lower_name.endswith(f".{candidate}")),
            None,
        )
        if known_suffix is not None and known_suffix != expected_suffix:
            raise SystemExit(
                f"plot_csv --{output_format} output must end in "
                f"{expected_suffix}, not {known_suffix}"
            )
        if known_suffix is None:
            output_path = Path(str(output_path) + expected_suffix)
    return output_format, output_path


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    export_request = resolve_export_request(args)

    try:
        # Import the GUI only after the arguments are parsed
        import tkinter as tk
    except ImportError as exc:
        raise SystemExit(
            "plot_csv requires tkinter, which is not available in this Python "
            "installation."
        ) from exc

    from .plot_csv_gui import PlotApp

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        if export_request is not None:
            raise SystemExit(
                "plot_csv export could not initialize Tk."
            ) from exc
        raise
    if export_request is not None:
        root.withdraw()
    app = PlotApp(root, suppress_windows=export_request is not None)
    # Load the state without file choosers
    if args.state is not None:
        try:
            app.load_state_path(
                args.state, prompt_for_csv=False, notify=False,
                raise_errors=True,
            )
        except (OSError, ValueError) as exc:
            root.destroy()
            raise SystemExit(f"plot_csv: could not load --state: {exc}") from exc
    # Save the figure and quit
    if export_request is not None:
        output_format, output_path = export_request
        try:
            saved_path = app.save_figure_to_path(output_path)
        except (OSError, TypeError, ValueError) as exc:
            root.destroy()
            raise SystemExit(
                f"plot_csv: could not export {output_format.upper()}: {exc}"
            ) from exc
        root.destroy()
        print(saved_path)
        return 0
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
