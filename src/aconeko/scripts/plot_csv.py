#!/usr/bin/env python3
"""
Starts the CSV plotting GUI or exports a plot state as a figure.
"""

from __future__ import annotations

import argparse


def build_parser():
    return argparse.ArgumentParser(
        prog="plot_csv",
        description=(
            "Open an interactive GUI for plotting CSV data."
        ),
    )


def main(argv: list[str] | None = None):
    build_parser().parse_args(argv)

    try:
        # Import the GUI only after the arguments are parsed
        import tkinter as tk
    except ImportError as exc:
        raise SystemExit(
            "plot_csv requires tkinter, which is not available in this Python "
            "installation."
        ) from exc

    from .plot_csv_gui import PlotApp

    root = tk.Tk()
    PlotApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
