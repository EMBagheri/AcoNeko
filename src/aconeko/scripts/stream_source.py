"""
Writes an HDF5 source file to an ADIOS2 SST stream, one step per timestep.
"""

from __future__ import annotations

import argparse
import re
import time as time_module

import h5py
import numpy as np

from aconeko.source_readers import _finite_scalar_attribute

try:
    import adios2.bindings as adios2
except Exception:  # pragma: no cover - exercised only without ADIOS2
    adios2 = None


def _pressure_reference(h5: h5py.File):
    """
    Returns the attribute pressure_reference of / or /static, 0 if the file has none.
    """
    for holder, label in ((h5, "/"), (h5.get("static"), "/static")):
        if holder is not None and "pressure_reference" in holder.attrs:
            raw = holder.attrs["pressure_reference"]
            return _finite_scalar_attribute(
                raw, f"attribute '{label}@pressure_reference' must be a finite scalar in Pa, got {raw!r}."
            )
    return 0.0


def _sorted_step_indices(h5: h5py.File):
    """
    Returns the sorted timestep numbers of the source file.
    """
    pattern = re.compile(r"^timestep_(\d+)$")
    indices = sorted(
        int(match.group(1)) for name in h5 for match in [pattern.match(name)] if match
    )
    if not indices:
        raise ValueError("source file contains no timestep_<i> groups.")
    return indices


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write an aconeko HDF5 source file to an ADIOS2 stream.")
    parser.add_argument("source_file", help="Offline aconeko HDF5 source file to replay")
    parser.add_argument("--stream-name", default="CurleStream")
    parser.add_argument("--io-name", default="curle_insitu_io")
    parser.add_argument("--data-transport", default=None,
                        help="Optional SST DataTransport parameter such as WAN")
    parser.add_argument("--pace", type=float, default=0.0,
                        help="Seconds to sleep between steps")
    parser.add_argument("--start-step", type=int, default=None)
    parser.add_argument("--end-step", type=int, default=None)
    args = parser.parse_args(argv)

    if adios2 is None:
        raise SystemExit(
            "adios2 Python bindings are not available. Install 'adios2' to stream."
        )

    with h5py.File(args.source_file, "r") as h5:
        # Read the static datasets (points, normals, area)
        points = np.asarray(h5["static/points"], dtype=float)
        normals = np.asarray(h5["static/normals"], dtype=float)
        area = np.asarray(h5["static/area"], dtype=float)
        n = int(points.shape[0])
        try:
            reference = _pressure_reference(h5)
        except ValueError as error:
            raise SystemExit(" ".join(str(error).split()))

        # Timesteps between start-step and end-step
        indices = _sorted_step_indices(h5)
        if args.start_step is not None:
            indices = [i for i in indices if i >= args.start_step]
        if args.end_step is not None:
            indices = [i for i in indices if i <= args.end_step]
        if len(indices) < 2:
            raise SystemExit("need at least two timesteps to stream.")

        ad = adios2.ADIOS()
        io = ad.DeclareIO(args.io_name)
        io.SetEngine("SST")
        if args.data_transport:
            io.SetParameter("DataTransport", str(args.data_transport))

        # Define the static, p, p_dot and meta variables
        shape, start, count = [n], [0], [n]
        statics = {
            "x": np.ascontiguousarray(points[:, 0]),
            "y": np.ascontiguousarray(points[:, 1]),
            "z": np.ascontiguousarray(points[:, 2]),
            "nx": np.ascontiguousarray(normals[:, 0]),
            "ny": np.ascontiguousarray(normals[:, 1]),
            "nz": np.ascontiguousarray(normals[:, 2]),
            "area": np.ascontiguousarray(area),
        }
        variables = {
            name: io.DefineVariable(name, values, shape, start, count, adios2.ConstantDims)
            for name, values in statics.items()
        }
        dynamic = np.zeros(n)
        for name in ("p", "p_dot"):
            variables[name] = io.DefineVariable(name, dynamic, shape, start, count,
                                                adios2.ConstantDims)
        meta = np.zeros(4)
        variables["meta"] = io.DefineVariable("meta", meta, [4], [0], [4],
                                              adios2.ConstantDims)

        engine = io.Open(args.stream_name, adios2.Mode.Write)
        print(f"[stream_source] publishing {len(indices)} steps of {n} point(s) "
              f"on '{args.stream_name}' (SST)", flush=True)

        # First step: static geometry
        engine.BeginStep()
        for name, values in statics.items():
            engine.Put(variables[name], values, adios2.Mode.Sync)
        engine.EndStep()

        # Without DT, the time to the previous step, the first takes the second
        times = [float(h5[f"timestep_{i}"].attrs["time"]) for i in indices]
        spacing = np.diff(times)
        for write_step, index in enumerate(indices, start=1):
            group = h5[f"timestep_{index}"]
            time_value = times[write_step - 1]
            dt_value = float(group.attrs.get("DT", 0.0))
            if dt_value <= 0.0:
                dt_value = float(spacing[max(write_step - 2, 0)])

            pressure = np.asarray(group["p"], dtype=float)
            # Subtract pressure_reference from p
            if reference != 0.0:
                pressure = pressure - reference

            engine.BeginStep()
            engine.Put(variables["p"], pressure, adios2.Mode.Sync)
            engine.Put(variables["p_dot"], np.asarray(group["p_dot"], dtype=float),
                       adios2.Mode.Sync)
            # Step meta: time, dt, timestep, write step
            meta[:] = (time_value, dt_value, float(index), float(write_step))
            engine.Put(variables["meta"], meta, adios2.Mode.Sync)
            engine.EndStep()

            if args.pace > 0.0:
                time_module.sleep(args.pace)

        # Final step with negative indices in meta
        engine.BeginStep()
        meta[:] = (0.0, 0.0, -1.0, -1.0)
        engine.Put(variables["meta"], meta, adios2.Mode.Sync)
        engine.EndStep()
        engine.Close()
        print("[stream_source] final marker sent, stream closed.", flush=True)


if __name__ == "__main__":
    main()
