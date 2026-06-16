#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import h5py


def timestep_numbers(h5: h5py.File) -> list[int]:
    # Sort the timesteps to ensure correct ordering
    return sorted(
        int(key.split("_", 1)[1])
        for key in h5.keys()
        if key.startswith("timestep_") and key.split("_", 1)[1].isdigit()
    )


def precision(dataset: h5py.Dataset) -> int:
    return 8 if dataset.dtype.itemsize >= 8 else 4


def topology_type(topology_shape: tuple[int, ...]) -> str:
    """
    Returns the XDMF topology type for the shape of static/topology.
    """
    if len(topology_shape) != 2:
        return "Polyvertex"
    nodes_per_cell = topology_shape[1]
    return {
        1: "Polyvertex",
        2: "Polyline",
        3: "Triangle",
        4: "Quadrilateral",
        8: "Hexahedron",
    }.get(nodes_per_cell, "Mixed")


def detect_kind(h5: h5py.File) -> str:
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



def normalize_kind(kind: str) -> str:
    """
    Checks that kind is auto, source or mic_array.
    """
    aliases = {
        "auto": "auto",
        "source": "source",
        "source_file": "source",
        "source-file": "source",
        "sourcefile": "source",
        "mic_array": "mic_array",
        "mic-array": "mic_array",
        "micarray": "mic_array",
        "mic": "mic_array",
    }
    key = kind.strip().lower()
    if key not in aliases:
        raise ValueError(f"Unknown XDMF kind: {kind}")
    return aliases[key]

def write_header(out) -> None:
    out.write('<?xml version="1.0" ?>\n')
    out.write('<Xdmf Version="3.0">\n')
    out.write('  <Domain>\n')
    out.write('    <Grid Name="Collection" GridType="Collection" CollectionType="Temporal">\n')


def write_footer(out) -> None:
    out.write('    </Grid>\n')
    out.write('  </Domain>\n')
    out.write('</Xdmf>\n')


def write_geometry(out, h5_name: str, n_points: int, point_precision: int) -> None:
    out.write('        <Geometry GeometryType="XYZ">\n')
    out.write(
        f'          <DataItem Dimensions="{n_points} 3" DataType="Float" '
        f'Format="HDF" Precision="{point_precision}">{h5_name}:/static/points</DataItem>\n'
    )
    out.write('        </Geometry>\n')


def write_source_topology(out, n_points: int) -> None:
    out.write(f'        <Topology TopologyType="Polyvertex" NumberOfElements="{n_points}"/>\n')


def write_mesh_topology(out, h5_name: str, topology_shape: tuple[int, ...]) -> None:
    topo_type = topology_type(topology_shape)
    if topo_type == "Polyvertex":
        out.write(f'        <Topology TopologyType="Polyvertex" NumberOfElements="{topology_shape[0]}"/>\n')
        return
    out.write(f'        <Topology TopologyType="{topo_type}" NumberOfElements="{topology_shape[0]}">\n')
    out.write(
        f'          <DataItem Dimensions="{topology_shape[0]} {topology_shape[1]}" '
        f'DataType="Int" Format="HDF" Precision="8">{h5_name}:/static/topology</DataItem>\n'
    )
    out.write('        </Topology>\n')


def write_attribute(out, h5_name: str, name: str, path: str, shape: tuple[int, ...], center: str, dtype_precision: int) -> None:
    # Vector for shape (n, 3), else scalar
    attr_type = "Vector" if len(shape) == 2 and shape[1] == 3 else "Scalar"
    dims = " ".join(str(value) for value in shape)
    out.write(f'        <Attribute Name="{name}" AttributeType="{attr_type}" Center="{center}">\n')
    out.write(
        f'          <DataItem Dimensions="{dims}" DataType="Float" Format="HDF" '
        f'Precision="{dtype_precision}">{h5_name}:{path}</DataItem>\n'
    )
    out.write('        </Attribute>\n')


def write_source_grid(out, h5: h5py.File, h5_name: str, step: int | None = None) -> None:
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
        for name in ("p", "p_dot"):
            if name in group:
                dataset = group[name]
                write_attribute(out, h5_name, name, f"/timestep_{step}/{name}", dataset.shape, "Node", precision(dataset))
    out.write('      </Grid>\n')


def write_mic_grid(out, h5: h5py.File, h5_name: str, step: int | None = None) -> None:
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
        write_mesh_topology(out, h5_name, topology.shape)
    else:
        write_source_topology(out, n_points)

    if step is not None:
        group = h5[f"timestep_{step}"]
        for name, dataset in group.items():
            if isinstance(dataset, h5py.Dataset) and dataset.shape and dataset.shape[0] == n_points:
                write_attribute(out, h5_name, name, f"/timestep_{step}/{name}", dataset.shape, "Node", precision(dataset))
    out.write('      </Grid>\n')


def generate_xdmf(hdf5_file: str | Path, kind: str = "auto", output: str | Path | None = None) -> Path:
    """
    Generates an XDMF file from an HDF5 file for visualization in Paraview.
    """

    hdf5_file = Path(hdf5_file)
    xdmf_file = Path(output) if output else hdf5_file.with_suffix(".xdmf")
    h5_name = hdf5_file.name

    with h5py.File(hdf5_file, "r") as h5, xdmf_file.open("w", encoding="utf-8") as out:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Create XDMF for aco_neko HDF5 files.")
    parser.add_argument("hdf5_file", help="Input HDF5 file")
    parser.add_argument("--kind", default="auto", help="auto, source, source-file, mic_array, mic-array, or micarray")
    parser.add_argument("--output", default=None, help="Output XDMF file")
    args = parser.parse_args()

    xdmf_file = generate_xdmf(args.hdf5_file, args.kind, args.output)
    print(f"Wrote {xdmf_file}")


if __name__ == "__main__":
    main()
