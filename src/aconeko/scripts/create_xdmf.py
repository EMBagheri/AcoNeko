#!/usr/bin/env python3
"""
Create XDMF files for aconeko source and microphone HDF5 files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py

from ..xdmf import (
    XdmfOutputCollisionError,
    _atomic_xdmf_text,
    _relative_hdf5_reference,
    _validate_xdmf_paths,
)


def write_attribute(out, h5_name: str, name: str, path: str, dataset: h5py.Dataset):
    # Vector for shape (n, 3), else scalar
    shape = dataset.shape
    attr_type = "Vector" if len(shape) == 2 and shape[1] == 3 else "Scalar"
    dims = " ".join(str(value) for value in shape)
    out.write(f'        <Attribute Name="{name}" AttributeType="{attr_type}" Center="Node">\n')
    out.write(
        f'          <DataItem Dimensions="{dims}" DataType="Float" Format="HDF" '
        f'Precision="{dataset.dtype.itemsize}">{h5_name}:{path}</DataItem>\n'
    )
    out.write('        </Attribute>\n')


def write_grid(out, h5: h5py.File, h5_name: str, kind: str, step: int | None = None):
    """
    Writes the grid of one timestep, or of the static data without timesteps.
    """
    points = h5["static/points"]
    n_points = points.shape[0]
    grid_name = f"timestep_{step}" if step is not None else kind
    out.write(f'      <Grid Name="{grid_name}" GridType="Uniform">\n')
    group = None if step is None else h5[f"timestep_{step}"]
    if group is not None:
        out.write(f'        <Time Value="{group.attrs.get("time", step)}"/>\n')
    # Geometry (Points)
    out.write('        <Geometry GeometryType="XYZ">\n')
    out.write(
        f'          <DataItem Dimensions="{n_points} 3" DataType="Float" '
        f'Format="HDF" Precision="{points.dtype.itemsize}">{h5_name}:/static/points</DataItem>\n'
    )
    out.write('        </Geometry>\n')

    # Topology
    topology = h5.get("static/topology") if kind == "mic_array" else None
    if topology is None:
        out.write(f'        <Topology TopologyType="Polyvertex" NumberOfElements="{n_points}"/>\n')
    else:
        shape = topology.shape
        if len(shape) not in (1, 2):
            raise ValueError(f"Unsupported topology shape for XDMF: {shape}")
        topology_type = "Mixed" if len(shape) == 1 else {
            1: "Polyvertex", 2: "Polyline", 3: "Triangle", 4: "Quadrilateral", 8: "Hexahedron",
        }.get(shape[1])
        if topology_type is None:
            raise ValueError(f"Unsupported fixed-width XDMF topology with {shape[1]} nodes per element.")
        if topology_type == "Polyvertex":
            out.write(f'        <Topology TopologyType="Polyvertex" NumberOfElements="{shape[0]}"/>\n')
        else:
            out.write(f'        <Topology TopologyType="{topology_type}" NumberOfElements="{shape[0]}">\n')
            out.write(
                f'          <DataItem Dimensions="{" ".join(str(value) for value in shape)}" '
                f'DataType="Int" Format="HDF" Precision="{topology.dtype.itemsize}">'
                f'{h5_name}:/static/topology</DataItem>\n'
            )
            out.write('        </Topology>\n')

    if kind == "source":
        # Attributes for static data
        for name in ("normals", "area"):
            if f"static/{name}" in h5:
                write_attribute(out, h5_name, name, f"/static/{name}", h5[f"static/{name}"])
        # Attributes for timestep data
        for name in ("p", "p_dot", "u", "u_dot", "rho", "rho_dot"):
            if group is not None and name in group:
                write_attribute(out, h5_name, name, f"/timestep_{step}/{name}", group[name])
    elif group is not None:
        for name, dataset in group.items():
            if isinstance(dataset, h5py.Dataset) and dataset.shape and dataset.shape[0] == n_points:
                write_attribute(out, h5_name, name, f"/timestep_{step}/{name}", dataset)
    out.write('      </Grid>\n')


def generate_xdmf(
    hdf5_file: str | Path,
    kind: str = "auto",
    output: str | Path | None = None,
    *,
    hdf5_reference_name: str | None = None,
    overwrite: bool = False,
):
    """
    Generates an XDMF file from an HDF5 file for visualization in Paraview.
    This includes points, topology, and the datasets of each timestep if available.
    """

    hdf5_file = Path(hdf5_file)
    xdmf_file = Path(output) if output else hdf5_file.with_suffix(".xdmf")
    _validate_xdmf_paths(hdf5_file, xdmf_file, overwrite=overwrite)
    if hdf5_reference_name is None:
        h5_name = _relative_hdf5_reference(hdf5_file, xdmf_file)
    else:
        h5_name = str(hdf5_reference_name)

    with h5py.File(hdf5_file, "r") as h5, _atomic_xdmf_text(hdf5_file, xdmf_file, overwrite=overwrite) as out:
        key = kind.strip().lower()
        if key not in {"auto", "source", "mic_array"}:
            raise ValueError(f"Unknown XDMF kind: {kind}")
        # Sort the timesteps to ensure correct ordering
        steps = sorted(
            int(name.split("_", 1)[1])
            for name in h5.keys()
            if name.startswith("timestep_") and name.split("_", 1)[1].isdigit()
        )
        if key == "auto":
            # source for p or p_dot in the first timestep, mic_array for p_acou or a static topology
            first = h5[f"timestep_{steps[0]}"] if steps else {}
            if "p" in first or "p_dot" in first:
                key = "source"
            else:
                key = "mic_array" if "p_acou" in first or "static/topology" in h5 else "source"
        # Begin XDMF content
        out.write('<?xml version="1.0" ?>\n')
        out.write('<Xdmf Version="3.0">\n')
        out.write('  <Domain>\n')
        out.write('    <Grid Name="Collection" GridType="Collection" CollectionType="Temporal">\n')
        # Check if there are any timesteps available
        if steps:
            # Iterate over sorted timesteps
            for step in steps:
                write_grid(out, h5, h5_name, key, step)
        else:
            # No timesteps available, write points and topology once
            write_grid(out, h5, h5_name, key)
        # End XDMF content
        out.write('    </Grid>\n')
        out.write('  </Domain>\n')
        out.write('</Xdmf>\n')
    return xdmf_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create XDMF for aconeko HDF5 files.")
    parser.add_argument("hdf5_file", help="Input HDF5 file")
    parser.add_argument("--kind", default="auto", help="auto, source, or mic_array")
    parser.add_argument("--output", default=None, help="Output XDMF file")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing XDMF output")
    args = parser.parse_args(argv)

    try:
        xdmf_file = generate_xdmf(args.hdf5_file, args.kind, args.output, overwrite=args.overwrite)
    except XdmfOutputCollisionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (OSError, KeyError, ValueError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"create_xdmf: error: {message}", file=sys.stderr)
        return 1
    print(f"Wrote {xdmf_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
