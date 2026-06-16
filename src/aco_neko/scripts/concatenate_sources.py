#!/usr/bin/env python3
"""
Concatenates source HDF5 files based on the time attributes of their timestep groups.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import yaml


def _get_first_time(file_path: str | Path) -> float:
    with h5py.File(file_path, "r") as h5:
        group = h5.get("timestep_1")
        if group is None:
            raise ValueError(f"{file_path} does not contain timestep_1.")
        return float(group.attrs["time"])


def _read_config(config_file: str | Path) -> tuple[list[str], str]:
    """
    Reads the source and output file names from the concatenate_source section of the YAML file.
    """
    with open(config_file, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    section = config.get("concatenate_source") or config.get("concatenate-source")
    if section is None:
        raise KeyError("Config must contain concatenate_source or concatenate-source.")

    source_files = (
        section.get("source_files")
        or section.get("source_file_names")
        or section.get("source-file-names")
    )
    output_file = section.get("output_file") or section.get("output_file_name") or section.get("output-file-name")

    if not source_files or not output_file:
        raise KeyError("Concatenation config must define source_files and output_file.")

    return list(source_files), str(output_file)


def concatenate_sources(source_files: list[str], output_file: str) -> None:
    """
    Concatenates the timesteps of the source files into one HDF5 file.
    """

    first_times = [_get_first_time(path) for path in source_files]
    output_timestep = 1

    with h5py.File(output_file, "w") as out_h5:
        for file_index, source_file in enumerate(source_files):
            next_first_time = first_times[file_index + 1] if file_index + 1 < len(source_files) else None

            with h5py.File(source_file, "r") as in_h5:
                if file_index == 0 and "static" in in_h5:
                    in_h5.copy("static", out_h5)

                timestep_keys = sorted(
                    (key for key in in_h5.keys() if key.startswith("timestep_")),
                    key=lambda key: int(key.split("_", 1)[1]),
                )

                for key in timestep_keys:
                    current_time = float(in_h5[key].attrs["time"])
                    if next_first_time is not None and current_time >= next_first_time:
                        break
                    out_key = f"timestep_{output_timestep}"
                    in_h5.copy(key, out_h5, out_key)
                    output_timestep += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Concatenate aco_neko source HDF5 files.")
    parser.add_argument("config_file", help="YAML file with concatenate_source settings")
    args = parser.parse_args()

    source_files, output_file = _read_config(args.config_file)
    concatenate_sources(source_files, output_file)
    print(f"Wrote {output_file}")


if __name__ == "__main__":
    main()
