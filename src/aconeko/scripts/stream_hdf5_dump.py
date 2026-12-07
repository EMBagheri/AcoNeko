"""
Writes the first steps of an ADIOS2 SST source stream to an HDF5 source file.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from uuid import uuid4

import h5py
import numpy as np

from aconeko.data import (
    AcousticAnalogyConfig,
    AcousticParameters,
    Adios2SourceConfig,
    ParallelConfig,
    SourceConfig,
    SourceLayout,
    SourceRegionConfig,
)
from aconeko.scripts.create_xdmf import generate_xdmf
from aconeko.source_readers import (
    Adios2StreamSourceReader,
    surface_ids_for_layout,
    write_hdf5_surface_set,
)


# Datasets of the static group and of each timestep group
_STATIC_FIELDS = ("points", "normals", "area")
_CURLE_FIELDS = ("p", "p_dot")
_PERMEABLE_FIELDS = ("p", "p_dot", "u", "u_dot")
_DENSITY_FIELDS = ("rho", "rho_dot")


class StreamDumpOutputCollisionError(RuntimeError):
    """
    Raised when the HDF5 or XDMF output exists or changes during the dump.
    """


@dataclass(frozen=True)
class _DumpReaderConfig:
    """
    Source, region, acoustic and parallel settings of the stream reader.
    """

    source: SourceConfig
    source_region: SourceRegionConfig
    acoustic_parameters: AcousticParameters
    acoustic_analogy: AcousticAnalogyConfig
    parallel: ParallelConfig


def _reader_config(*, io_name: str, stream_name: str):
    """
    Settings of an adios2_stream source with unit sound speed and density.
    """
    return _DumpReaderConfig(
        source=SourceConfig(
            mode="adios2_stream",
            adios2=Adios2SourceConfig(
                io_name=io_name,
                stream_name=stream_name,
            ),
        ),
        source_region=SourceRegionConfig(),
        acoustic_parameters=AcousticParameters(sound_speed=1.0, density=1.0),
        acoustic_analogy=AcousticAnalogyConfig(model="auto"),
        parallel=ParallelConfig(decomposition="source", parallel_io=False),
    )


def _create_reader(config, comm):
    return Adios2StreamSourceReader(config, comm=comm)


def _write_path(mpi_context) -> str:
    """
    Returns the HDF5 path: serial for one rank, mpio with parallel h5py and gather to rank 0 otherwise.
    """
    if int(mpi_context.size) <= 1:
        return "serial"
    if bool(h5py.get_config().mpi):
        return "mpio"
    return "gather"


def _write_path_message(write_path: str) -> str:
    if write_path == "mpio":
        return "MPI-parallel HDF5 (mpio)"
    if write_path == "gather":
        return "rank-0 serial HDF5 after an MPI gather"
    return "rank-0 serial HDF5"


def _stage_path(path: Path, token: str) -> Path:
    return path.parent / f".{path.name}.{token}.partial"


def _unlink_if_present(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _cleanup_committed_temporary(path: Path) -> None:

    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        print(
            f"[stream_hdf5_dump] warning: could not remove temporary {path}: {exc}",
            file=sys.stderr,
            flush=True,
        )


def _path_lexists(path: Path) -> bool:
    return os.path.lexists(os.fspath(path))


def _path_signature(path: Path):
    stat = path.lstat()
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_mode,
        stat.st_size,
        stat.st_mtime_ns,
    )


def _snapshot_existing(paths) -> dict[Path, tuple[int, ...]]:
    snapshots = {}
    for path in paths:
        try:
            snapshots[path] = _path_signature(path)
        except FileNotFoundError:
            # Skip a path removed in the meantime
            continue
    return snapshots


def _publish_staged_dump(
    staged_hdf5: Path,
    output: Path,
    *,
    staged_sidecar: Path | None,
    sidecar: Path,
    overwrite: bool,
    expected_existing: dict[Path, tuple[int, ...]] | None = None,
) -> None:
    """
    Moves the written HDF5 and XDMF files to their output names.
    """

    targets = (output, sidecar)
    existing = tuple(path for path in targets if _path_lexists(path))
    if existing and not overwrite:
        names = ", ".join(str(path) for path in existing)
        raise StreamDumpOutputCollisionError(
            f"Stream dump output already exists: {names}."
        )

    if not overwrite:
        installed: list[Path] = []
        try:
            os.link(staged_hdf5, output)
            installed.append(output)
            if staged_sidecar is not None:
                os.link(staged_sidecar, sidecar)
                installed.append(sidecar)
            elif _path_lexists(sidecar):
                raise StreamDumpOutputCollisionError(
                    "Stream dump sidecar appeared during saving: "
                    f"{sidecar}."
                )
        except BaseException as exc:
            for target in reversed(installed):
                _unlink_if_present(target)
            if isinstance(exc, FileExistsError):
                raise StreamDumpOutputCollisionError(
                    "Stream dump output appeared during saving."
                ) from exc
            raise
        _cleanup_committed_temporary(staged_hdf5)
        if staged_sidecar is not None:
            _cleanup_committed_temporary(staged_sidecar)
        return

    if expected_existing is None:
        expected_existing = _snapshot_existing(existing)
    for target in existing:
        expected = expected_existing.get(target)
        if expected is None or _path_signature(target) != expected:
            raise StreamDumpOutputCollisionError(
                "Stream dump output changed during capture: "
                f"{target}."
            )

    token = uuid4().hex
    backups: dict[Path, Path] = {}
    installed: list[Path] = []
    try:
        for target in existing:
            backup = target.parent / f".{target.name}.{token}.backup"
            os.replace(target, backup)
            backups[target] = backup

        os.replace(staged_hdf5, output)
        installed.append(output)
        if staged_sidecar is not None:
            os.replace(staged_sidecar, sidecar)
            installed.append(sidecar)
    except BaseException:
        for target in reversed(installed):
            _unlink_if_present(target)
        for target, backup in backups.items():
            if _path_lexists(backup):
                os.replace(backup, target)
        raise
    else:
        for backup in backups.values():
            _cleanup_committed_temporary(backup)


class _OfflineLayoutWriter:
    """
    Writes the static group and the timestep_<i> groups of the HDF5 source file.
    """

    def __init__(
        self,
        output: Path,
        *,
        contract: str,
        layout: SourceLayout,
        mpi_context,
    ):
        self.output = Path(output)
        self.contract = contract
        self.layout = layout
        self.mpi_context = mpi_context
        self.write_path = _write_path(mpi_context)
        self.h5: h5py.File | None = None
        self._opened = False
        self._written_steps: set[int] = set()
        self._previous_time: float | None = None
        self._density_explicit: bool | None = None

    def open(self, geometry) -> None:
        """
        Static group with points, normals, area and the surface set.
        """
        self._validate_geometry(geometry)
        if self.mpi_context.is_root:
            self.output.parent.mkdir(parents=True, exist_ok=True)
        self.mpi_context.barrier()

        if self.write_path == "mpio":
            self.h5 = h5py.File(
                self.output,
                "w",
                driver="mpio",
                comm=self.mpi_context.comm,
            )
            static = self.h5.create_group("static")
            if geometry.surface_set is not None:
                write_hdf5_surface_set(static, geometry.surface_set)
            for name in _STATIC_FIELDS:
                local = self._local_array(name, getattr(geometry, name))
                shape = self._global_shape(name)
                dataset = static.create_dataset(name, shape=shape, dtype=np.float64)
                if self.layout.local_count:
                    dataset[self.layout.local_slice] = local
        else:
            gathered = {
                name: self._gather_array(self._local_array(name, getattr(geometry, name)))
                for name in _STATIC_FIELDS
            }
            if self.mpi_context.is_root:
                self.h5 = h5py.File(self.output, "w")
                static = self.h5.create_group("static")
                if geometry.surface_set is not None:
                    write_hdf5_surface_set(static, geometry.surface_set)
                for name in _STATIC_FIELDS:
                    values = gathered[name]
                    assert values is not None
                    self._validate_global_array(name, values)
                    static.create_dataset(name, data=values, dtype=np.float64)

        self._opened = True

    def write_step(self, step, *, density_explicit: bool = False) -> None:
        """
        Group timestep_<i> of step i holds its time and DT as attributes.
        """
        if not self._opened:
            raise RuntimeError("Open the HDF5 dump writer before writing a step.")

        step_index = int(step.step_index)
        if step_index < 0:
            raise ValueError("Cannot dump a negative stream step index.")
        if step_index in self._written_steps:
            raise ValueError(f"Duplicate stream step index {step_index}.")

        # Density fields rho and rho_dot only if the stream sends them
        if self.contract == "fwh_permeable":
            if self._density_explicit is None:
                self._density_explicit = bool(density_explicit)
            elif self._density_explicit != bool(density_explicit):
                raise ValueError(
                    "Permeable density presence changed while writing the dump."
                )
            fields = _PERMEABLE_FIELDS + (
                _DENSITY_FIELDS if self._density_explicit else ()
            )
        elif self.contract == "curle":
            fields = _CURLE_FIELDS
        else:
            raise ValueError(f"Unsupported stream type '{self.contract}'.")

        local_values = {
            name: self._local_array(name, getattr(step, name)) for name in fields
        }
        # Number the groups by write, as in a Curle source file
        group_name = f"timestep_{len(self._written_steps) + 1}"
        # DT is the time to the previous sample, the first group takes the second one
        dt = step.dt if self._previous_time is None else step.time - self._previous_time

        if self.write_path == "mpio":
            h5 = self._require_file()
            group = h5.create_group(group_name)
            group.attrs["time"] = np.float64(step.time)
            group.attrs["DT"] = np.float64(dt)
            for name, local in local_values.items():
                dataset = group.create_dataset(
                    name,
                    shape=self._global_shape(name),
                    dtype=np.float64,
                )
                if self.layout.local_count:
                    dataset[self.layout.local_slice] = local
        else:
            gathered = {
                name: self._gather_array(values) for name, values in local_values.items()
            }
            if self.mpi_context.is_root:
                group = self._require_file().create_group(group_name)
                group.attrs["time"] = np.float64(step.time)
                group.attrs["DT"] = np.float64(dt)
                for name, values in gathered.items():
                    assert values is not None
                    self._validate_global_array(name, values)
                    group.create_dataset(name, data=values, dtype=np.float64)
        if len(self._written_steps) == 1 and self.h5 is not None:
            self.h5["timestep_1"].attrs["DT"] = np.float64(dt)

        self._written_steps.add(step_index)
        self._previous_time = float(step.time)

    def close(self) -> None:
        if not self._opened and self.h5 is None:
            return
        try:
            if self.h5 is not None:
                self.h5.flush()
            self.mpi_context.barrier()
            if self.h5 is not None:
                self.h5.close()
                self.h5 = None
            self.mpi_context.barrier()
        finally:
            self._opened = False

    def _validate_geometry(self, geometry) -> None:
        """
        surface_ids of each point must match those of the surface set.
        """
        if int(geometry.global_size) != int(self.layout.global_size):
            raise ValueError(
                "Stream geometry global size does not match the source layout."
            )
        for name in _STATIC_FIELDS:
            self._local_array(name, getattr(geometry, name))
        if geometry.surface_set is None:
            if geometry.surface_ids is not None:
                raise ValueError(
                    "Stream geometry has surface_ids without surface_set metadata."
                )
            return
        if geometry.surface_ids is None:
            raise ValueError(
                "Stream geometry has surface_set metadata but no per-point surface_ids."
            )
        expected_ids = surface_ids_for_layout(geometry.surface_set, self.layout)
        actual_ids = np.ascontiguousarray(
            np.asarray(geometry.surface_ids, dtype=np.int32)
        )
        if actual_ids.shape != expected_ids.shape:
            raise ValueError(
                "Local stream surface_ids must have shape "
                f"{expected_ids.shape}, got {actual_ids.shape}."
            )
        mismatch = np.flatnonzero(actual_ids != expected_ids)
        if mismatch.size:
            local_index = int(mismatch[0])
            raise ValueError(
                "Local stream surface_ids contradict surface_offsets at global "
                f"index {self.layout.local_start + local_index}: expected "
                f"{int(expected_ids[local_index])}, got {int(actual_ids[local_index])}."
            )

    def _local_array(self, name: str, values) -> np.ndarray:
        if values is None:
            raise ValueError(f"Stream field '{name}' is required by {self.contract}.")
        array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
        expected_shape = self._local_shape(name)
        if tuple(array.shape) != expected_shape:
            raise ValueError(
                f"Local stream field '{name}' must have shape {expected_shape}, "
                f"got {tuple(array.shape)}."
            )
        return array

    def _local_shape(self, name: str) -> tuple[int, ...]:
        count = int(self.layout.local_count)
        # Shape: (count, 3) for points, normals, u and u_dot, else (count,)
        if name in {"points", "normals", "u", "u_dot"}:
            return (count, 3)
        return (count,)

    def _global_shape(self, name: str) -> tuple[int, ...]:
        count = int(self.layout.global_size)
        if name in {"points", "normals", "u", "u_dot"}:
            return (count, 3)
        return (count,)

    def _validate_global_array(self, name: str, values: np.ndarray) -> None:
        expected = self._global_shape(name)
        if tuple(values.shape) != expected:
            raise ValueError(
                f"Gathered stream field '{name}' must have shape {expected}, "
                f"got {tuple(values.shape)}."
            )

    def _gather_array(self, local: np.ndarray) -> np.ndarray | None:
        if self.write_path == "gather":
            if self.mpi_context.comm is None:
                raise RuntimeError("MPI gather fallback requires a communicator.")
            pieces = self.mpi_context.comm.gather(local, root=0)
            if not self.mpi_context.is_root:
                return None
            return np.ascontiguousarray(np.concatenate(pieces, axis=0))
        if self.mpi_context.is_root:
            return local
        return None

    def _require_file(self) -> h5py.File:
        if self.h5 is None:
            raise RuntimeError("The rank-0 HDF5 dump file is not open.")
        return self.h5


def dump_stream(
    *,
    io_name: str = "permeable_fwh_insitu_io",
    stream_name: str = "PermeableFwhStream",
    output: str | Path = "out.h5",
    steps: int,
    xdmf: bool = True,
    overwrite: bool = False,
) -> None:
    """
    Saves the first steps of the stream, by default in out.h5 and out.xmf.
    """

    requested_steps = int(steps)
    if requested_steps < 1:
        raise ValueError("--steps must be a positive integer.")

    from aconeko.mpi_utils import MpiContext

    context = MpiContext()
    output_path = Path(output)
    canonical_sidecar = output_path.with_suffix(".xmf")
    sidecar_path = canonical_sidecar if xdmf else None
    expected_existing = _snapshot_existing(
        (output_path, canonical_sidecar)
    )
    collisions = tuple(
        path for path in (output_path, canonical_sidecar)
        if path in expected_existing
    )
    if collisions and not overwrite:
        names = ", ".join(str(path) for path in collisions)
        raise StreamDumpOutputCollisionError(
            f"Stream dump output already exists: {names}."
        )

    token = uuid4().hex if context.is_root else None
    if int(context.size) > 1:
        if context.comm is None:
            raise RuntimeError("Parallel stream dump requires a communicator.")
        token = context.comm.bcast(token, root=0)
    assert token is not None
    staged_output = _stage_path(output_path, token)
    staged_sidecar = _stage_path(canonical_sidecar, token) if xdmf else None

    config = _reader_config(io_name=io_name, stream_name=stream_name)
    reader = _create_reader(config, context.comm)

    iterator = None
    writer = None
    reader_opened = False
    dumped_steps = 0
    completed = False
    try:
        try:
            reader.open()
            reader_opened = True
            global_size = int(reader.get_global_source_size())
            contract = reader.detect_stream_contract()
            if contract not in {"curle", "fwh_permeable"}:
                raise ValueError(f"Unsupported stream type '{contract}'.")

            # Read points, normals and area of the source surface
            layout = context.split_source_range(global_size)
            geometry = reader.read_static_geometry(layout)
            writer = _OfflineLayoutWriter(
                staged_output,
                contract=contract,
                layout=layout,
                mpi_context=context,
            )
            if context.is_root:
                kind = "permeable FW-H" if contract == "fwh_permeable" else "Curle"
                print(
                    f"[stream_hdf5_dump] {kind} stream, "
                    f"HDF5 write path: {_write_path_message(writer.write_path)}.",
                    flush=True,
                )
            writer.open(geometry)

            # Read the step fields and write them as timestep groups
            iterator = iter(reader.iter_step_handles())
            for _ in range(requested_steps):
                try:
                    handle = next(iterator)
                except StopIteration:
                    break
                step = reader.read_step(handle, layout)
                density_explicit = (
                    reader.permeable_density_is_explicit()
                    if contract == "fwh_permeable"
                    else False
                )
                writer.write_step(step, density_explicit=density_explicit)
                dumped_steps += 1

            if dumped_steps != requested_steps:
                raise RuntimeError(
                    f"Stream ended after {dumped_steps} dynamic step(s), "
                    f"requested {requested_steps}."
                )
            completed = True
        finally:
            try:
                close_iterator = getattr(iterator, "close", None)
                if callable(close_iterator):
                    close_iterator()
            finally:
                try:
                    if reader_opened:
                        reader.close()
                finally:
                    if writer is not None:
                        writer.close()
    except BaseException:
        if context.is_root:
            _unlink_if_present(staged_output)
            if staged_sidecar is not None:
                _unlink_if_present(staged_sidecar)
        raise

    # XDMF file pointing to the HDF5 output
    if completed and context.is_root:
        try:
            if staged_sidecar is not None:
                hdf5_reference = os.path.relpath(
                    output_path, start=canonical_sidecar.parent
                )
                generate_xdmf(
                    staged_output,
                    kind="source",
                    output=staged_sidecar,
                    hdf5_reference_name=hdf5_reference,
                    overwrite=True,
                )
            _publish_staged_dump(
                staged_output,
                output_path,
                staged_sidecar=staged_sidecar,
                sidecar=canonical_sidecar,
                overwrite=overwrite,
                expected_existing=expected_existing,
            )
        except BaseException:
            _unlink_if_present(staged_output)
            if staged_sidecar is not None:
                _unlink_if_present(staged_sidecar)
            raise

    if context.is_root:
        suffix = f" and {sidecar_path}" if sidecar_path is not None else ""
        print(
            f"[stream_hdf5_dump] wrote {dumped_steps} step(s) to "
            f"{output_path}{suffix}, reader closed without waiting for a final marker.",
            flush=True,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture a short ADIOS2 SST source stream as an offline aconeko HDF5 file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--io-name", default="permeable_fwh_insitu_io")
    parser.add_argument("--stream-name", default="PermeableFwhStream")
    parser.add_argument("--output", type=Path, default=Path("out.h5"))
    parser.add_argument(
        "--steps",
        type=int,
        required=True,
        help="Number of dynamic steps to dump before cleanly closing the reader",
    )
    parser.add_argument(
        "--xdmf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write a .xmf point-cloud file (default is true)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing HDF5/XMF output pair",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        dump_stream(
            io_name=args.io_name,
            stream_name=args.stream_name,
            output=args.output,
            steps=args.steps,
            xdmf=args.xdmf,
            overwrite=args.overwrite,
        )
        return 0
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        print(f"[stream_hdf5_dump] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
