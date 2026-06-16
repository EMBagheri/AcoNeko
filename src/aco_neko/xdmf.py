"""
XDMF file of the receiver pressure in an HDF5 output, for ParaView.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import h5py
import numpy as np


TimeMap = Mapping[int, float]


def write_mic_array_xdmf(
    hdf5_file_path: str | Path,
    xdmf_file_path: str | Path | None = None,
    *,
    n_points: int | None = None,
    topology_shape: tuple[int, ...] | None = None,
    timesteps: TimeMap | None = None,
) -> Path:
    """
    Writes the XDMF file of the receiver pressure in an HDF5 file.
    """

    hdf5_path = Path(hdf5_file_path)
    if xdmf_file_path is None:
        xdmf_path = hdf5_path.with_suffix(".xdmf")
    else:
        xdmf_path = Path(xdmf_file_path)

    metadata = _mic_metadata(hdf5_path, n_points=n_points, topology_shape=topology_shape, timesteps=timesteps)
    hdf_name = hdf5_path.name

    with xdmf_path.open("w", encoding="utf-8") as xdmf:
        xdmf.write('<?xml version="1.0" ?>\n')
        xdmf.write('<Xdmf Version="3.0">\n')
        xdmf.write('  <Domain>\n')
        xdmf.write('    <Grid CollectionType="Temporal" GridType="Collection" Name="Collection">\n')

        for step, time_value in metadata["timesteps"]:
            group_name = f"timestep_{step}"
            xdmf.write(f'      <Grid Name="Timestep_{step}" GridType="Uniform">\n')
            xdmf.write(f'        <Time Value="{time_value:.16e}"/>\n')
            _write_geometry(xdmf, hdf_name, metadata["n_points"])
            _write_topology(xdmf, hdf_name, metadata["topology_shape"])
            xdmf.write('        <Attribute Name="p_acou" AttributeType="Scalar" Center="Node">\n')
            xdmf.write(
                f'          <DataItem Dimensions="{metadata["n_points"]}" DataType="Float" '
                f'Format="HDF" Precision="4">{hdf_name}:/{group_name}/p_acou</DataItem>\n'
            )
            xdmf.write('        </Attribute>\n')
            xdmf.write('      </Grid>\n')

        xdmf.write('    </Grid>\n')
        xdmf.write('  </Domain>\n')
        xdmf.write('</Xdmf>\n')

    return xdmf_path


def write_source_file_xdmf(
    hdf5_file_path: str | Path,
    xdmf_file_path: str | Path | None = None,
) -> Path:
    hdf5_path = Path(hdf5_file_path)
    if xdmf_file_path is None:
        xdmf_path = hdf5_path.with_suffix(".xdmf")
    else:
        xdmf_path = Path(xdmf_file_path)

    with h5py.File(hdf5_path, "r") as h5:
        if "static/points" not in h5:
            raise KeyError(f"{hdf5_path} is missing /static/points.")
        n_points = int(h5["static/points"].shape[0])
        topology_shape = tuple(h5["static/topology"].shape) if "static/topology" in h5 else (n_points,)
        timesteps = []
        for key in h5:
            if key.startswith("timestep_"):
                step = int(key.split("_", 1)[1])
                time_value = float(h5[key].attrs.get("time", step))
                timesteps.append((step, time_value))
        timesteps.sort(key=lambda item: item[0])

    hdf_name = hdf5_path.name
    with xdmf_path.open("w", encoding="utf-8") as xdmf:
        xdmf.write('<?xml version="1.0" ?>\n')
        xdmf.write('<Xdmf Version="3.0">\n')
        xdmf.write('  <Domain>\n')
        xdmf.write('    <Grid CollectionType="Temporal" GridType="Collection" Name="Collection">\n')
        for step, time_value in timesteps:
            group_name = f"timestep_{step}"
            xdmf.write(f'      <Grid Name="Timestep_{step}" GridType="Uniform">\n')
            xdmf.write(f'        <Time Value="{time_value:.16e}"/>\n')
            _write_geometry(xdmf, hdf_name, n_points)
            _write_topology(xdmf, hdf_name, topology_shape)
            for attr_name in ("p", "p_dot"):
                xdmf.write(f'        <Attribute Name="{attr_name}" AttributeType="Scalar" Center="Node">\n')
                xdmf.write(
                    f'          <DataItem Dimensions="{n_points}" DataType="Float" '
                    f'Format="HDF" Precision="8">{hdf_name}:/{group_name}/{attr_name}</DataItem>\n'
                )
                xdmf.write('        </Attribute>\n')
            xdmf.write('      </Grid>\n')
        xdmf.write('    </Grid>\n')
        xdmf.write('  </Domain>\n')
        xdmf.write('</Xdmf>\n')

    return xdmf_path


def _mic_metadata(
    hdf5_path: Path,
    *,
    n_points: int | None,
    topology_shape: tuple[int, ...] | None,
    timesteps: TimeMap | None,
) -> dict[str, object]:
    """
    Collects the sizes, times and precisions of the XDMF and reads what is not given from the HDF5 file.
    """
    if n_points is not None and topology_shape is not None and timesteps is not None:
        sorted_steps = sorted((int(step), float(time)) for step, time in timesteps.items())
        return {"n_points": int(n_points), "topology_shape": tuple(topology_shape), "timesteps": sorted_steps}

    with h5py.File(hdf5_path, "r") as h5:
        if "static/points" not in h5:
            raise KeyError(f"{hdf5_path} is missing /static/points.")
        n_points_out = int(h5["static/points"].shape[0]) if n_points is None else int(n_points)
        if topology_shape is None:
            if "static/topology" in h5:
                topology_shape_out = tuple(h5["static/topology"].shape)
            else:
                topology_shape_out = (n_points_out,)
        else:
            topology_shape_out = tuple(topology_shape)

        # Find the timesteps in the timestep_N groups that hold p_acou
        if timesteps is None:
            sorted_steps = []
            for key in h5:
                if key.startswith("timestep_") and "p_acou" in h5[key]:
                    step = int(key.split("_", 1)[1])
                    sorted_steps.append((step, float(h5[key].attrs.get("time", step))))
            sorted_steps.sort(key=lambda item: item[0])
        else:
            sorted_steps = sorted((int(step), float(time)) for step, time in timesteps.items())

    return {"n_points": n_points_out, "topology_shape": topology_shape_out, "timesteps": sorted_steps}


def _write_geometry(xdmf, hdf_name: str, n_points: int) -> None:
    xdmf.write('        <Geometry Type="XYZ">\n')
    xdmf.write(
        f'          <DataItem Dimensions="{n_points} 3" DataType="Float" '
        f'Format="HDF" Precision="4">{hdf_name}:/static/points</DataItem>\n'
    )
    xdmf.write('        </Geometry>\n')


def _write_topology(xdmf, hdf_name: str, topology_shape: tuple[int, ...]) -> None:
    # Cells of one type, shape (n_elem, n_node), or mixed cells, shape (n_item,)
    if len(topology_shape) == 2:
        n_elem, n_node = topology_shape
        topology_type = _topology_type_from_nodes(n_node)
        xdmf.write(f'        <Topology Type="{topology_type}" Dimensions="{n_elem}">\n')
        xdmf.write(
            f'          <DataItem Dimensions="{n_elem} {n_node}" DataType="Int" '
            f'Format="HDF" Precision="8">{hdf_name}:/static/topology</DataItem>\n'
        )
    elif len(topology_shape) == 1:
        n_item = topology_shape[0]
        xdmf.write(f'        <Topology TopologyType="Mixed" Dimensions="{n_item}">\n')
        xdmf.write(
            f'          <DataItem Dimensions="{n_item}" DataType="Int" '
            f'Format="HDF" Precision="8">{hdf_name}:/static/topology</DataItem>\n'
        )
    else:
        raise ValueError(f"Unsupported topology shape for XDMF: {topology_shape}")
    xdmf.write('        </Topology>\n')


def _topology_type_from_nodes(n_node: int) -> str:
    if n_node == 2:
        return "Polyline"
    if n_node == 3:
        return "Triangle"
    if n_node == 4:
        return "Quadrilateral"
    return "Polyvertex"
