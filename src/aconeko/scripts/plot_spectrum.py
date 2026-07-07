#!/usr/bin/env python3
"""
Starts the GUI for PSD plots of NPZ, WAV and MAT signals.
"""

from __future__ import annotations

import argparse


def build_parser():
    return argparse.ArgumentParser(
        prog="plot_spectrum",
        description=(
            "Open an interactive GUI for plotting sound spectra from "
            "NPZ/WAV/MAT signals."
        ),
    )


def main(argv: list[str] | None = None):
    build_parser().parse_args(argv)

    try:
        # Import the GUI only after the arguments are parsed
        import tkinter as tk
    except ImportError as exc:
        raise SystemExit(
            "plot_spectrum requires tkinter, which is not available in this Python "
            "installation."
        ) from exc

    from .plot_spectrum_gui import PSDApp

    root = tk.Tk()
    PSDApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
