#!/usr/bin/env python3
"""
Computes the PSD, band levels and overall level of each receiver signal in an NPZ file.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from ..spectral_toolkit import (
    REFERENCE_PRESSURE_PA,
    WINDOW_NAMES,
    apply_a_weighting,
    band_levels,
    complete_samples,
    overall_level,
    sound_pressure_level,
    welch,
)
from .npz_signal import load_npz_signals

DEFAULT_SEGMENT_STEPS = 1024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aconeko-spectral-report",
        description=(
            "Compute PSD, fractional-octave band levels and SPL from a receiver NPZ file."
        ),
    )
    parser.add_argument("input", help="Receiver NPZ file written by the solver")
    parser.add_argument(
        "--narrowband-csv",
        default=None,
        help="Path to the narrowband CSV table (frequency, PSD, SPL)",
    )
    parser.add_argument(
        "--band-csv",
        default=None,
        help="Path to the band level CSV table",
    )
    parser.add_argument(
        "--octave-fraction",
        type=int,
        default=3,
        choices=(1, 3),
        help="1 for 1/1-octave or 3 for 1/3-octave IEC base-2 bands",
    )
    parser.add_argument(
        "--reference-pressure-pa",
        type=float,
        default=REFERENCE_PRESSURE_PA,
        help="SPL reference pressure in Pa (default is 2e-5)",
    )
    parser.add_argument(
        "--a-weighting",
        action="store_true",
        help="Apply IEC 61672 A-weighting, levels in dB(A)",
    )
    parser.add_argument(
        "--f-min-hz", type=float, default=None, help="Lower analysis band edge"
    )
    parser.add_argument(
        "--f-max-hz", type=float, default=None, help="Upper analysis band edge"
    )
    parser.add_argument(
        "--segment-steps",
        type=int,
        default=None,
        help=f"Welch segment length in samples, default is {DEFAULT_SEGMENT_STEPS} or the signal length if shorter",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.5,
        help="Welch segment overlap fraction in [0, 1)",
    )
    parser.add_argument(
        "--window",
        default="hann",
        help=f"Welch window, one of {', '.join(WINDOW_NAMES)}",
    )
    return parser


def _write_csv(path, header, columns):
    matrix = np.column_stack(columns)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for row in matrix:
            handle.write(",".join(f"{value:.10g}" for value in row) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Read the receiver signals
    try:
        times, values, _ = load_npz_signals(args.input)
        with np.load(args.input, allow_pickle=False) as data:
            time_complete = data["time_complete"] if "time_complete" in data.files else None
        if time_complete is not None:
            total = values.shape[0]
            values = complete_samples(times, values, time_complete)
            print(f"[aconeko] {values.shape[0]} complete samples of {total} used per receiver.", file=sys.stderr)
    except (KeyError, ValueError) as error:
        raise SystemExit(f"'{args.input}': {error}") from error
    # Welch PSD with the mean timestep of the signals
    dt = float(np.mean(np.diff(times)))
    segment = args.segment_steps
    if segment is None:
        segment = min(DEFAULT_SEGMENT_STEPS, values.shape[0])
        if segment < DEFAULT_SEGMENT_STEPS:
            print(
                f"[aconeko] signal shorter than {DEFAULT_SEGMENT_STEPS} samples, one segment of {segment} samples used.",
                file=sys.stderr,
            )
    try:
        frequencies, psd, n_segments = welch(
            values,
            1.0 / dt,
            segment_length=segment,
            overlap=args.overlap,
            window=args.window,
        )
    except ValueError as error:
        raise SystemExit(f"'{args.input}': {error}") from error
    print(
        f"[aconeko] Welch: {n_segments} segment(s) of {segment} samples, "
        f"overlap {args.overlap:g}, window '{args.window}'.",
        file=sys.stderr,
    )

    # A-weighting of the PSD if requested
    weighted = apply_a_weighting(frequencies, psd) if args.a_weighting else psd
    suffix = "db_a" if args.a_weighting else "db"
    psd_name = "psd_a_weighted_pa2_per_hz" if args.a_weighting else "psd_pa2_per_hz"

    # Narrowband level from the PSD times the frequency spacing
    spacing = float(np.mean(np.diff(frequencies)))
    narrowband_db = sound_pressure_level(
        weighted * spacing, reference_pressure_pa=args.reference_pressure_pa
    )
    if args.narrowband_csv:
        header = ["frequency_hz"]
        columns = [frequencies]
        for index in range(psd.shape[1]):
            header.append(f"{psd_name}_receiver_{index}")
            columns.append(weighted[:, index])
        for index in range(psd.shape[1]):
            header.append(f"level_{suffix}_receiver_{index}")
            columns.append(narrowband_db[:, index])
        _write_csv(args.narrowband_csv, header, columns)
        print(f"[aconeko] wrote {args.narrowband_csv}", file=sys.stderr)

    # Fractional-octave band levels
    centers, levels = band_levels(
        frequencies,
        psd,
        fraction=args.octave_fraction,
        f_min_hz=args.f_min_hz,
        f_max_hz=args.f_max_hz,
        reference_pressure_pa=args.reference_pressure_pa,
        a_weighted=args.a_weighting,
    )
    if args.band_csv:
        header = ["band_center_hz"]
        columns = [centers]
        for index in range(psd.shape[1]):
            header.append(f"band_level_{suffix}_receiver_{index}")
            columns.append(levels[:, index])
        _write_csv(args.band_csv, header, columns)
        print(f"[aconeko] wrote {args.band_csv}", file=sys.stderr)

    # Overall level of each receiver
    overall = overall_level(
        frequencies,
        psd,
        reference_pressure_pa=args.reference_pressure_pa,
        a_weighted=args.a_weighting,
        f_min_hz=args.f_min_hz,
        f_max_hz=args.f_max_hz,
    )
    unit = "dB(A)" if args.a_weighting else "dB"
    for index, value in enumerate(np.atleast_1d(overall)):
        print(f"receiver {index}: overall level {value:.3f} {unit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
