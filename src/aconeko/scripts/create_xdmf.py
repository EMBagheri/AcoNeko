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


def timestep_numbers(h5: h5py.File):
    # Sort the timesteps to ensure correct ordering
    return sorted(
        int(key.split("_", 1)[1])
        for key in h5.keys()
        if key.startswith("timestep_") and key.split("_", 1)[1].isdigit()
    )


def precision(dataset: h5py.Dataset):
    return int(dataset.dtype.itemsize)


def topology_type(topology_shape: tuple[int, ...]):
    """
    Returns the XDMF topology type for the shape of static/topology.
    """
    if len(topology_shape) == 1:
        return "Mixed"
    if len(topology_shape) != 2:
        raise ValueError(f"Unsupported topology shape for XDMF: {topology_shape}")
    nodes_per_cell = topology_shape[1]
    known_type = {
        1: "Polyvertex",
        2: "Polyline",
        3: "Triangle",
        4: "Quadrilateral",
        8: "Hexahedron",
    }.get(nodes_per_cell)
    if known_type is None:
        raise ValueError(
            "Unsupported fixed-width XDMF topology with "
            f"{nodes_per_cell} nodes per element."
        )
    return known_type


def detect_kind(h5: h5py.File):
    """
    Returns source for p or p_dot in the first timestep, mic_array for p_acou or a static topology.
    """
    steps = timestep_numbers(h5)
    if steps:
        first_group = h5[f"timestep_{steps[0]}"]
        if "p" in first_group or "p_dot" in first_group:
            return "source"
        if "p_acou" in first_group:
            return "mic_array"
    if "static/topology" in h5:
        return "mic_array"
    return "source"


def normalize_kind(kind: str):
    """
    Checks that kind is auto, source or mic_array.
    """
    key = kind.strip().lower()
    if key not in {"auto", "source", "mic_array"}:
        raise ValueError(f"Unknown XDMF kind: {kind}")
    return key


def write_header(out):
    out.write('<?xml version="1.0" ?>\n')
    out.write('<Xdmf Version="3.0">\n')
    out.write('  <Domain>\n')
    out.write('    <Grid Name="Collection" GridType="Collection" CollectionType="Temporal">\n')


def write_footer(out):
    out.write('    </Grid>\n')
    out.write('  </Domain>\n')
    out.write('</Xdmf>\n')


def write_geometry(out, h5_name: str, n_points: int, point_precision: int):
    out.write('        <Geometry GeometryType="XYZ">\n')
    out.write(
        f'          <DataItem Dimensions="{n_points} 3" DataType="Float" '
        f'Format="HDF" Precision="{point_precision}">{h5_name}:/static/points</DataItem>\n'
    )
    out.write('        </Geometry>\n')


def write_source_topology(out, n_points: int):
    out.write(f'        <Topology TopologyType="Polyvertex" NumberOfElements="{n_points}"/>\n')


def write_mesh_topology(
    out,
    h5_name: str,
    topology_shape: tuple[int, ...],
    topology_precision: int,
):
    topo_type = topology_type(topology_shape)
    if topo_type == "Polyvertex" and len(topology_shape) == 2:
        out.write(f'        <Topology TopologyType="Polyvertex" NumberOfElements="{topology_shape[0]}"/>\n')
        return
    if len(topology_shape) == 1:
        out.write(
            f'        <Topology TopologyType="Mixed" NumberOfElements="{topology_shape[0]}">\n'
        )
        dimensions = str(topology_shape[0])
    else:
        out.write(
            f'        <Topology TopologyType="{topo_type}" NumberOfElements="{topology_shape[0]}">\n'
        )
        dimensions = f"{topology_shape[0]} {topology_shape[1]}"
    out.write(
        f'          <DataItem Dimensions="{dimensions}" '
        f'DataType="Int" Format="HDF" Precision="{topology_precision}">'
        f'{h5_name}:/static/topology</DataItem>\n'
    )
    out.write('        </Topology>\n')


def write_attribute(out, h5_name: str, name: str, path: str, shape: tuple[int, ...], center: str, dtype_precision: int):
    # Vector for shape (n, 3), else scalar
    attr_type = "Vector" if len(shape) == 2 and shape[1] == 3 else "Scalar"
    dims = " ".join(str(value) for value in shape)
    out.write(f'        <Attribute Name="{name}" AttributeType="{attr_type}" Center="{center}">\n')
    out.write(
        f'          <DataItem Dimensions="{dims}" DataType="Float" Format="HDF" '
        f'Precision="{dtype_precision}">{h5_name}:{path}</DataItem>\n'
    )
    out.write('        </Attribute>\n')


def write_source_grid(out, h5: h5py.File, h5_name: str, step: int | None = None):
    points = h5["static/points"]
    n_points = points.shape[0]
    grid_name = f"timestep_{step}" if step is not None else "source"
    out.write(f'      <Grid Name="{grid_name}" GridType="Uniform">\n')
    if step is not None:
        group = h5[f"timestep_{step}"]
        out.write(f'        <Time Value="{group.attrs.get("time", step)}"/>\n')
    # Geometry (Points)
    write_geometry(out, h5_name, n_points, precision(points))
    # Topology
    write_source_topology(out, n_points)

    # Attributes for static data
    for name in ("normals", "area"):
        path = f"static/{name}"
        if path in h5:
            dataset = h5[path]
            write_attribute(out, h5_name, name, f"/static/{name}", dataset.shape, "Node", precision(dataset))

    # Attributes for timestep data
    if step is not None:
        group = h5[f"timestep_{step}"]
        for name in ("p", "p_dot", "u", "u_dot", "rho", "rho_dot"):
            if name in group:
                dataset = group[name]
                write_attribute(out, h5_name, name, f"/timestep_{step}/{name}", dataset.shape, "Node", precision(dataset))
    out.write('      </Grid>\n')


def write_mic_grid(out, h5: h5py.File, h5_name: str, step: int | None = None):
    points = h5["static/points"]
    n_points = points.shape[0]
    topology = h5.get("static/topology")
    grid_name = f"timestep_{step}" if step is not None else "mic_array"
    out.write(f'      <Grid Name="{grid_name}" GridType="Uniform">\n')
    if step is not None:
        group = h5[f"timestep_{step}"]
        out.write(f'        <Time Value="{group.attrs.get("time", step)}"/>\n')
    write_geometry(out, h5_name, n_points, precision(points))
    if topology is not None:
        write_mesh_topology(out, h5_name, topology.shape, precision(topology))
    else:
        write_source_topology(out, n_points)

    if step is not None:
        group = h5[f"timestep_{step}"]
        for name, dataset in group.items():
            if isinstance(dataset, h5py.Dataset) and dataset.shape and dataset.shape[0] == n_points:
                write_attribute(out, h5_name, name, f"/timestep_{step}/{name}", dataset.shape, "Node", precision(dataset))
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
    h5_name = (
        _relative_hdf5_reference(hdf5_file, xdmf_file)
        if hdf5_reference_name is None
        else str(hdf5_reference_name)
    )

    with h5py.File(hdf5_file, "r") as h5, _atomic_xdmf_text(
        hdf5_file,
        xdmf_file,
        overwrite=overwrite,
    ) as out:
        kind = normalize_kind(kind)
        actual_kind = detect_kind(h5) if kind == "auto" else kind
        steps = timestep_numbers(h5)
        # Begin XDMF content
        write_header(out)
        # Check if there are any timesteps available
        if steps:
            # Iterate over sorted timesteps
            for step in steps:
                if actual_kind == "source":
                    write_source_grid(out, h5, h5_name, step)
                elif actual_kind == "mic_array":
                    write_mic_grid(out, h5, h5_name, step)
                else:
                    raise ValueError(f"Unknown XDMF kind: {actual_kind}")
        else:
            # No timesteps available, write points and topology once
            if actual_kind == "source":
                write_source_grid(out, h5, h5_name)
            elif actual_kind == "mic_array":
                write_mic_grid(out, h5, h5_name)
            else:
                raise ValueError(f"Unknown XDMF kind: {actual_kind}")
        # End XDMF content
        write_footer(out)
    return xdmf_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create XDMF for aconeko HDF5 files.")
    parser.add_argument("hdf5_file", help="Input HDF5 file")
    parser.add_argument(
        "--kind",
        default="auto",
        help="auto, source, or mic_array",
    )
    parser.add_argument("--output", default=None, help="Output XDMF file")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing XDMF output",
    )
    args = parser.parse_args(argv)

    try:
        xdmf_file = generate_xdmf(
            args.hdf5_file,
            args.kind,
            args.output,
            overwrite=args.overwrite,
        )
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
