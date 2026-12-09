"""
Writes the first steps of an ADIOS2 SST source stream to an HDF5 source file.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import h5py
import numpy as np

from aconeko.data import AcousticAnalogyConfig, Adios2SourceConfig, SourceConfig, SourceRegionConfig
from aconeko.scripts.create_xdmf import generate_xdmf
from aconeko.source_readers import Adios2StreamSourceReader, write_hdf5_surface_set


class StreamDumpOutputCollisionError(RuntimeError):
    """
    Raised when the HDF5 or XDMF output exists.
    """


def _write_dump(reader, context, staged: Path, requested_steps: int) -> int:
    """
    Writes the static group and the first dynamic steps of the stream to the HDF5 file staged.
    """
    # HDF5 path: serial for one rank, mpio with parallel h5py and gather to rank 0 otherwise
    if context.size <= 1:
        write_path, write_path_text = "serial", "rank-0 serial HDF5"
    elif h5py.get_config().mpi:
        write_path, write_path_text = "mpio", "MPI-parallel HDF5 (mpio)"
    else:
        write_path, write_path_text = "gather", "rank-0 serial HDF5 after an MPI gather"
    h5 = None
    opened = False
    written: set[int] = set()

    def write_arrays(group, arrays):
        for name, values in arrays.items():
            local = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
            if write_path == "mpio":
                # Shape: (count, 3) for points, normals, u and u_dot, else (count,)
                n = layout.global_size
                shape = (n, 3) if name in ("points", "normals", "u", "u_dot") else (n,)
                dataset = group.create_dataset(name, shape=shape, dtype=np.float64)
                if layout.local_count:
                    dataset[layout.local_slice] = local
            elif write_path == "gather":
                pieces = context.comm.gather(local, root=0)
                if context.is_root:
                    gathered = np.ascontiguousarray(np.concatenate(pieces, axis=0))
                    group.create_dataset(name, data=gathered, dtype=np.float64)
            else:
                group.create_dataset(name, data=local, dtype=np.float64)

    def close_file():
        if opened or h5 is not None:
            if h5 is not None:
                h5.flush()
            context.barrier()
            if h5 is not None:
                h5.close()
            context.barrier()

    with ExitStack() as stack:
        stack.callback(close_file)
        reader.open()
        stack.callback(reader.close)
        global_size = int(reader.get_global_source_size())
        reader.take_layout_from_stream()

        # Read points, normals and area of the source surface
        layout = context.split_source_range(global_size)
        geometry = reader.read_static_geometry(layout)
        if context.is_root:
            kind = "permeable FW-H" if reader.permeable else "Curle"
            print(f"[stream_hdf5_dump] {kind} stream, HDF5 write path: {write_path_text}.", flush=True)

        # Static group with points, normals, area and the surface set
        if context.is_root:
            staged.parent.mkdir(parents=True, exist_ok=True)
        context.barrier()
        if write_path == "mpio":
            h5 = h5py.File(staged, "w", driver="mpio", comm=context.comm)
        elif context.is_root:
            h5 = h5py.File(staged, "w")
        static = None if h5 is None else h5.create_group("static")
        if h5 is not None:
            # The streamed pressure has its reference subtracted
            h5.attrs["pressure_reference"] = np.float64(0.0)
        if static is not None and geometry.surface_set is not None:
            write_hdf5_surface_set(static, geometry.surface_set)
        write_arrays(static, {name: getattr(geometry, name) for name in ("points", "normals", "area")})
        opened = True

        # Read the step fields and write them as timestep groups
        iterator = iter(reader.iter_step_handles())
        stack.callback(iterator.close)
        previous_time = None
        for _ in range(requested_steps):
            try:
                handle = next(iterator)
            except StopIteration:
                break
            step = reader.read_step(handle, layout)
            # Density fields rho and rho_dot only if the stream sends them
            names = ("p", "p_dot", "u", "u_dot", "rho", "rho_dot")
            fields = [name for name in names if getattr(step, name) is not None]
            if int(step.step_index) in written:
                raise ValueError(f"Duplicate stream step index {int(step.step_index)}.")
            # Number the groups by write, as in a Curle source file
            group_name = f"timestep_{len(written) + 1}"
            # DT is the time to the previous sample, the first group takes the second one
            dt = step.dt if previous_time is None else step.time - previous_time
            group = None
            if h5 is not None:
                group = h5.create_group(group_name)
                group.attrs["time"] = np.float64(step.time)
                group.attrs["DT"] = np.float64(dt)
            write_arrays(group, {name: getattr(step, name) for name in fields})
            if len(written) == 1 and h5 is not None:
                h5["timestep_1"].attrs["DT"] = np.float64(dt)
            written.add(int(step.step_index))
            previous_time = float(step.time)

        if len(written) != requested_steps:
            raise RuntimeError(f"Stream ended after {len(written)} dynamic step(s), requested {requested_steps}.")
    return len(written)


def dump_stream(
    *,
    io_name: str = "permeable_fwh_insitu_io",
    stream_name: str = "PermeableFwhStream",
    output: str | Path = "out.h5",
    steps: int,
    write_xdmf: bool = True,
    overwrite: bool = False,
    open_timeout_secs: float = 5.0,
    data_transport: str | None = None,
) -> None:
    """
    Saves the first steps of the stream, by default in out.h5 and out.xmf.
    """

    requested_steps = int(steps)
    if requested_steps < 1:
        raise ValueError("--steps must be a positive integer.")
    if not open_timeout_secs > 0.0:
        raise ValueError("--open-timeout-secs must be positive.")

    from aconeko.mpi_utils import MpiContext

    context = MpiContext()
    output_path = Path(output)
    sidecar = output_path.with_suffix(".xmf")
    existing = []
    for path in (output_path, sidecar):
        try:
            path.lstat()
            existing.append(path)
        except FileNotFoundError:
            continue
    if existing and not overwrite:
        names = ", ".join(str(path) for path in existing)
        raise StreamDumpOutputCollisionError(f"Stream dump output already exists: {names}.")
    staged = output_path.with_name(f".{output_path.name}.partial")
    staged_sidecar = sidecar.with_name(f".{sidecar.name}.partial")

    # Settings of an adios2_stream source, its layout is taken from the stream
    config = SimpleNamespace(
        source=SourceConfig(mode="adios2_stream", adios2=Adios2SourceConfig(
            io_name=io_name, stream_name=stream_name, data_transport=data_transport,
            open_timeout_secs=open_timeout_secs,
        )),
        source_region=SourceRegionConfig(),
        acoustic_analogy=AcousticAnalogyConfig(),
        config_file=None,
    )
    reader = Adios2StreamSourceReader(config, comm=context.comm)
    try:
        dumped_steps = _write_dump(reader, context, staged, requested_steps)
        # XDMF file pointing to the HDF5 output
        if context.is_root:
            if write_xdmf:
                generate_xdmf(
                    staged, kind="source", output=staged_sidecar,
                    hdf5_reference_name=os.path.relpath(output_path, start=sidecar.parent), overwrite=True,
                )
            os.replace(staged, output_path)
            if write_xdmf:
                os.replace(staged_sidecar, sidecar)
            else:
                # Remove the XDMF file of a replaced output
                sidecar.unlink(missing_ok=True)
    except BaseException:
        if context.is_root:
            staged.unlink(missing_ok=True)
            staged_sidecar.unlink(missing_ok=True)
        raise

    if context.is_root:
        suffix = f" and {sidecar}" if write_xdmf else ""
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
        "--steps", type=int, required=True, help="Number of dynamic steps to dump before cleanly closing the reader"
    )
    parser.add_argument(
        "--write-xdmf",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write a .xmf point-cloud file (default is true)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing HDF5/XMF output pair")
    parser.add_argument(
        "--open-timeout-secs", type=float, default=5.0, help="Seconds to wait for the stream writer (default is 5)"
    )
    parser.add_argument("--data-transport", default=None, help="Optional SST DataTransport parameter such as WAN")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        dump_stream(
            io_name=args.io_name,
            stream_name=args.stream_name,
            output=args.output,
            steps=args.steps,
            write_xdmf=args.write_xdmf,
            overwrite=args.overwrite,
            open_timeout_secs=args.open_timeout_secs,
            data_transport=args.data_transport,
        )
        return 0
    except (KeyError, OSError, RuntimeError, ValueError) as exc:
        print(f"[stream_hdf5_dump] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
