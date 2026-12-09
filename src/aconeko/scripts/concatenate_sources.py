#!/usr/bin/env python3
"""
Concatenates source HDF5 files based on the time attributes of their timestep groups.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import sys
import tempfile

import h5py
import numpy as np

from aconeko.config import REQUIRED, ConfigError, read_keys, read_yaml_file


class OutputCollisionError(RuntimeError):
    """
    Raised when the output file exists or is one of the sources.
    """


class SourceCompatibilityError(RuntimeError):
    """
    Raised when a source file has invalid or incompatible geometry, datasets or times.
    """


def _read_config(config_file: str | Path):
    """
    Reads the source and output file names from the concatenate_source section of the YAML file.
    """
    raw = read_yaml_file(config_file)
    unknown = sorted(set(raw) - {"concatenate_source"})
    if unknown:
        raise ConfigError(f"Unknown top-level config section(s): {unknown}")
    if raw.get("concatenate_source") is None:
        raise ConfigError("Missing required section 'concatenate_source'.")
    section = read_keys(raw["concatenate_source"], "concatenate_source", {
        "source_files": (_file_names, REQUIRED),
        "output_file": (_file_name, REQUIRED),
    })

    # Relative paths start from the folder of the YAML file
    base = Path(config_file).resolve().parent
    return [str(base / path) for path in section["source_files"]], str(base / section["output_file"])


def _file_name(value, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{name} must be a nonempty file name, got {value!r}.")
    return Path(value).expanduser()


def _file_names(value, name: str) -> list[Path]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{name} must be a nonempty list of file names, got {value!r}.")
    return [_file_name(item, f"{name}[]") for item in value]


def _hash_array(hasher, value) -> None:
    array = np.asarray(value)
    hasher.update(str(array.dtype).encode("utf-8"))
    hasher.update(repr(array.shape).encode("ascii"))
    if array.dtype.kind in {"O", "S", "U"}:
        hasher.update(repr(array.tolist()).encode("utf-8"))
    else:
        hasher.update(np.ascontiguousarray(array).tobytes())


def _hash_attributes(hasher, attributes) -> None:
    for name in sorted(attributes):
        hasher.update(b"attribute\0")
        hasher.update(name.encode("utf-8"))
        _hash_array(hasher, attributes[name])


def _static_fingerprint(static: h5py.Group) -> str:
    """
    Hashes the datasets and attributes of the static group.
    """
    hasher = hashlib.sha256()
    attributes = dict(static.attrs)
    if "pressure_reference" in attributes:
        reference = np.asarray(attributes["pressure_reference"])
        if reference.shape == () and reference.dtype.kind in "iuf":
            attributes["pressure_reference"] = np.float64(reference)
    _hash_attributes(hasher, attributes)

    def visit(name, obj):
        if isinstance(obj, h5py.Group):
            hasher.update(b"group\0")
            hasher.update(name.encode("utf-8"))
            _hash_attributes(hasher, obj.attrs)
            return
        if not isinstance(obj, h5py.Dataset):
            raise SourceCompatibilityError(f"unsupported HDF5 object at /static/{name}")
        hasher.update(b"dataset\0")
        hasher.update(name.encode("utf-8"))
        hasher.update(str(obj.dtype).encode("utf-8"))
        hasher.update(repr(obj.shape).encode("ascii"))
        _hash_attributes(hasher, obj.attrs)
        if obj.shape == ():
            _hash_array(hasher, obj[()])
            return
        if obj.shape[0] == 0:
            return
        item_count = max(1, int(np.prod(obj.shape[1:], dtype=np.int64)))
        rows = max(1, (8 * 1024 * 1024) // (max(1, int(obj.dtype.itemsize)) * item_count))
        for start in range(0, obj.shape[0], rows):
            _hash_array(hasher, obj[start : start + rows])

    static.visititems(visit)
    return hasher.hexdigest()


def _attribute_schema(attributes, *, omit_values=()):
    result = []
    for name in sorted(attributes):
        value = np.asarray(attributes[name])
        entry = [name, str(value.dtype), value.shape]
        if name not in omit_values:
            if value.dtype.kind in {"O", "S", "U"}:
                entry.append(repr(value.tolist()))
            else:
                entry.append(np.ascontiguousarray(value).tobytes())
        result.append(tuple(entry))
    return tuple(result)


def _timestep_schema(group: h5py.Group):
    """
    Lists the datasets, shapes, types and attributes of a timestep group.
    """
    schema = [("group", "", _attribute_schema(group.attrs, omit_values={"time", "DT"}))]

    def visit(name, obj):
        if isinstance(obj, h5py.Group):
            schema.append(("group", name, _attribute_schema(obj.attrs)))
        elif isinstance(obj, h5py.Dataset):
            schema.append(("dataset", name, obj.shape, str(obj.dtype), _attribute_schema(obj.attrs)))
        else:
            raise SourceCompatibilityError(f"unsupported HDF5 object in timestep at {name}")

    group.visititems(visit)
    return tuple(sorted(schema, key=lambda entry: (entry[0], entry[1])))


def _validate_static_geometry(path: Path, static: h5py.Group) -> None:
    """
    Checks the static points, normals and area of a source file.
    """
    missing = [name for name in ("points", "normals", "area") if name not in static]
    if missing:
        raise SourceCompatibilityError(f"source '{path}' /static is missing geometry dataset(s): {missing}")
    points = static["points"]
    normals = static["normals"]
    area = static["area"]
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 1:
        raise SourceCompatibilityError(f"source '{path}' /static/points must have shape (n, 3)")
    if normals.shape != points.shape:
        raise SourceCompatibilityError(
            f"source '{path}' /static/normals shape {normals.shape} does not match points shape {points.shape}"
        )
    if area.shape != (points.shape[0],):
        raise SourceCompatibilityError(
            f"source '{path}' /static/area shape {area.shape} does not match point count {points.shape[0]}"
        )
    for name, dataset in (("points", points), ("normals", normals), ("area", area)):
        if not np.issubdtype(dataset.dtype, np.number):
            raise SourceCompatibilityError(f"source '{path}' /static/{name} must be numeric")
        if not np.all(np.isfinite(dataset[...])):
            raise SourceCompatibilityError(f"source '{path}' /static/{name} contains non-finite values")


def _inspect_source(path: Path, handle: h5py.File):
    """
    Reads the static fingerprint, timestep groups and times of a source file.
    """
    if "static" not in handle or not isinstance(handle["static"], h5py.Group):
        raise SourceCompatibilityError(f"source '{path}' is missing /static")
    _validate_static_geometry(path, handle["static"])
    fingerprint = _static_fingerprint(handle["static"])

    # Gather all timestep groups and sort them numerically
    timestep_keys = []
    for key in handle.keys():
        if not key.startswith("timestep_"):
            continue
        suffix = key.removeprefix("timestep_")
        if not suffix.isdigit() or int(suffix) < 1:
            raise SourceCompatibilityError(f"source '{path}' has invalid timestep group name '{key}'")
        timestep_keys.append(key)
    timestep_keys.sort(key=lambda key: int(key.removeprefix("timestep_")))
    if not timestep_keys or timestep_keys[0] != "timestep_1":
        raise SourceCompatibilityError(f"source '{path}' must start with timestep_1")

    # Strictly increasing times and one field schema for all timesteps
    times = []
    schema = None
    for key in timestep_keys:
        group = handle[key]
        if not isinstance(group, h5py.Group):
            raise SourceCompatibilityError(f"source '{path}' object '{key}' must be a group")
        if "time" not in group.attrs:
            raise SourceCompatibilityError(f"source '{path}' {key} is missing required 'time' attribute")
        try:
            current_time = float(group.attrs["time"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise SourceCompatibilityError(f"source '{path}' {key} has a non-scalar time attribute") from exc
        if not np.isfinite(current_time):
            raise SourceCompatibilityError(f"source '{path}' {key} has non-finite time {current_time}")
        if times and current_time <= times[-1]:
            raise SourceCompatibilityError(f"source '{path}' times are not strictly increasing at {key}")
        times.append(current_time)
        if schema is None:
            schema = _timestep_schema(group)
        elif _timestep_schema(group) != schema:
            raise SourceCompatibilityError(f"source '{path}' field schema changes at {key}")

    # Reference pressure that the reader subtracts from p
    reference = None
    if "pressure_reference" in handle.attrs:
        value = np.asarray(handle.attrs["pressure_reference"])
        if value.shape != () or value.dtype.kind not in "iuf":
            raise SourceCompatibilityError(f"source '{path}' root attribute pressure_reference must be a real number")
        reference = float(value)
    return {
        "static_fingerprint": fingerprint,
        "schema": schema,
        "pressure_reference": reference,
        "timestep_keys": timestep_keys,
        "times": times,
    }


def concatenate_sources(
    source_files: list[str | Path],
    output_file: str | Path,
    *,
    overwrite: bool = False,
):
    """
    Concatenates the timesteps of the source files into one HDF5 file.
    """

    if not source_files:
        raise SourceCompatibilityError("at least one source file is required")
    # Check the output path against the sources
    sources = [Path(os.path.abspath(Path(path).expanduser())) for path in source_files]
    output = Path(os.path.abspath(Path(output_file).expanduser()))
    source_identities = [path.resolve(strict=False) for path in sources]
    if len(set(source_identities)) != len(source_identities):
        raise SourceCompatibilityError("source_files contains duplicate paths")
    if output.resolve(strict=False) in source_identities:
        raise OutputCollisionError(f"output '{output}' is also an input source and cannot be replaced")
    if os.path.lexists(output):
        if output.is_symlink() and not output.exists():
            raise OutputCollisionError(f"output '{output}' is a dangling symlink and cannot be replaced")
        for source in sources:
            try:
                if os.path.samefile(output, source):
                    raise OutputCollisionError(f"output '{output}' aliases an input source and cannot be replaced")
            except FileNotFoundError:
                continue
        if not overwrite:
            raise OutputCollisionError(f"output already exists: {output}. Pass --overwrite to replace it")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"output directory does not exist: {output.parent}")

    with ExitStack() as stack:
        # Open the source HDF5 files
        handles = []
        for source in sources:
            try:
                handles.append(stack.enter_context(h5py.File(source, "r")))
            except OSError as exc:
                raise SourceCompatibilityError(f"could not open source '{source}': {exc}") from exc

        # Compare the static group and timestep datasets with the first source
        manifests = [_inspect_source(source, handle) for source, handle in zip(sources, handles)]
        for source, manifest in zip(sources[1:], manifests[1:]):
            for key, what in (
                ("static_fingerprint", "static geometry/metadata"),
                ("schema", "timestep field schema"),
                ("pressure_reference", "root attribute pressure_reference"),
            ):
                if manifest[key] != manifests[0][key]:
                    raise SourceCompatibilityError(f"source '{source}' {what} differs from '{sources[0]}'")
        # Determine the first timestep time for each file, always take overlapping data from the next file
        first_times = [manifest["times"][0] for manifest in manifests]
        if any(later <= earlier for earlier, later in zip(first_times, first_times[1:])):
            raise SourceCompatibilityError("source_files must be ordered by strictly increasing first time")

        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent)
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            output_timestep = 1
            # Open the output HDF5 file for writing
            with h5py.File(temporary, "w") as out_h5:
                # Copy the 'static' group from the first file into the output file
                handles[0].copy("static", out_h5)
                # Keep the root attributes of the first file
                for name, value in handles[0].attrs.items():
                    out_h5.attrs[name] = value
                # Loop over each source file in order
                for index, (handle, manifest) in enumerate(zip(handles, manifests)):
                    # Determine the threshold: first timestep time of the next file (or None if last file)
                    next_first = first_times[index + 1] if index + 1 < len(first_times) else None
                    for key, current_time in zip(manifest["timestep_keys"], manifest["times"]):
                        # When we reach a timestep that overlaps, we stop processing this file
                        # and proceed with the next file.
                        if next_first is not None and current_time >= next_first:
                            break
                        # Copy the group if current_time is less than the next file's first timestep time
                        handle.copy(key, out_h5, f"timestep_{output_timestep}")
                        output_timestep += 1
                out_h5.flush()
            os.replace(temporary, output)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Concatenate compatible aconeko source HDF5 files.")
    parser.add_argument("config_file", help="YAML file with concatenate_source settings")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output")
    return parser


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    try:
        source_files, output_file = _read_config(args.config_file)
        concatenate_sources(source_files, output_file, overwrite=bool(args.overwrite))
    except (OutputCollisionError, SourceCompatibilityError, OSError, KeyError, ValueError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"concatenate_sources: error: {message}", file=sys.stderr)
        return 1
    print(f"Wrote {output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
