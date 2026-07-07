"""
XDMF file of the receiver pressure in an HDF5 output, for ParaView.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from typing import Mapping
from uuid import uuid4

import h5py


TimeMap = Mapping[int, float]


class XdmfOutputCollisionError(FileExistsError):
    """
    Raised if the XDMF file exists and overwrite is False.
    """


class XdmfInputOutputCollisionError(XdmfOutputCollisionError):
    """
    Raised if the XDMF path is the HDF5 file itself.
    """


def write_mic_array_xdmf(
    hdf5_file_path: str | Path,
    xdmf_file_path: str | Path | None = None,
    *,
    n_points: int | None = None,
    topology_shape: tuple[int, ...] | None = None,
    timesteps: TimeMap | None = None,
    point_precision: int | None = None,
    topology_precision: int | None = None,
    attribute_precision: int | None = None,
    hdf5_reference_name: str | None = None,
    overwrite: bool = False,
):
    """
    Writes the XDMF file of the receiver pressure in an HDF5 file.

    Parameters
    ----------
    hdf5_file_path : str or Path
        HDF5 file with static/points and the groups timestep_N.
    xdmf_file_path : str or Path, optional
        XDMF file (default is the HDF5 path with the suffix .xdmf).
    n_points : int, optional
        Number of receivers.
    topology_shape : tuple of int, optional
        Shape of static/topology.
    timesteps : dict, optional
        Time of each timestep number N.
    point_precision, topology_precision, attribute_precision : int, optional
        Bytes per value of the points, the topology and p_acou.
    hdf5_reference_name : str, optional
        Name of the HDF5 file in the XDMF (default is its path relative to the XDMF file).
    overwrite : bool
        Replace an existing XDMF file (default is False).

    Returns
    -------
    Path
        Path of the XDMF file.
    """

    hdf5_path = Path(hdf5_file_path)
    if xdmf_file_path is None:
        xdmf_path = hdf5_path.with_suffix(".xdmf")
    else:
        xdmf_path = Path(xdmf_file_path)

    _validate_xdmf_paths(hdf5_path, xdmf_path, overwrite=overwrite)
    metadata = _mic_metadata(
        hdf5_path,
        n_points=n_points,
        topology_shape=topology_shape,
        timesteps=timesteps,
        point_precision=point_precision,
        topology_precision=topology_precision,
        attribute_precision=attribute_precision,
    )
    hdf_name = (
        _relative_hdf5_reference(hdf5_path, xdmf_path)
        if hdf5_reference_name is None
        else str(hdf5_reference_name)
    )

    with _atomic_xdmf_text(hdf5_path, xdmf_path, overwrite=overwrite) as xdmf:
        _write_header(xdmf)

        # One uniform grid per timestep with points, topology and p_acou
        for step, time_value, precision in metadata["timesteps"]:
            group_name = f"timestep_{step}"
            xdmf.write(f'      <Grid Name="Timestep_{step}" GridType="Uniform">\n')
            xdmf.write(f'        <Time Value="{time_value:.16e}"/>\n')
            _write_geometry(
                xdmf,
                hdf_name,
                metadata["n_points"],
                precision=metadata["point_precision"],
            )
            _write_topology(
                xdmf,
                hdf_name,
                metadata["topology_shape"],
                n_points=metadata["n_points"],
                precision=metadata["topology_precision"],
            )
            _write_scalar_attribute(
                xdmf,
                hdf_name,
                name="p_acou",
                path=f"/{group_name}/p_acou",
                n_points=metadata["n_points"],
                precision=precision,
            )
            xdmf.write('      </Grid>\n')

        _write_footer(xdmf)

    return xdmf_path


def _mic_metadata(
    hdf5_path: Path,
    *,
    n_points: int | None,
    topology_shape: tuple[int, ...] | None,
    timesteps: TimeMap | None,
    point_precision: int | None,
    topology_precision: int | None,
    attribute_precision: int | None,
):
    """
    Collects the sizes, times and precisions of the XDMF and reads what is not given from the HDF5 file.
    """
    if (
        n_points is not None
        and timesteps is not None
        and point_precision is not None
        and topology_precision is not None
        and attribute_precision is not None
    ):
        sorted_steps = sorted(
            (int(step), float(time), int(attribute_precision))
            for step, time in timesteps.items()
        )
        return {
            "n_points": int(n_points),
            "topology_shape": (
                None if topology_shape is None else tuple(topology_shape)
            ),
            "timesteps": sorted_steps,
            "point_precision": int(point_precision),
            "topology_precision": int(topology_precision),
        }

    with h5py.File(hdf5_path, "r") as h5:
        if "static/points" not in h5:
            raise KeyError(f"{hdf5_path} is missing /static/points.")
        points = h5["static/points"]
        n_points_out = int(points.shape[0]) if n_points is None else int(n_points)
        point_precision_out = (
            _dataset_precision(points)
            if point_precision is None
            else int(point_precision)
        )
        if topology_shape is None:
            if "static/topology" in h5:
                topology_shape_out = tuple(h5["static/topology"].shape)
            else:
                topology_shape_out = None
        else:
            topology_shape_out = tuple(topology_shape)
        topology_precision_out = (
            _dataset_precision(h5["static/topology"])
            if topology_precision is None and "static/topology" in h5
            else 8 if topology_precision is None else int(topology_precision)
        )

        # Find the timesteps in the timestep_N groups that hold p_acou
        if timesteps is None:
            sorted_steps = []
            for key in h5:
                if key.startswith("timestep_") and "p_acou" in h5[key]:
                    step = int(key.split("_", 1)[1])
                    dataset = h5[key]["p_acou"]
                    precision = (
                        _dataset_precision(dataset)
                        if attribute_precision is None
                        else int(attribute_precision)
                    )
                    sorted_steps.append(
                        (step, float(h5[key].attrs.get("time", step)), precision)
                    )
            sorted_steps.sort(key=lambda item: item[0])
        else:
            if attribute_precision is None:
                sorted_steps = []
                for step, time in timesteps.items():
                    dataset = h5[f"timestep_{int(step)}/p_acou"]
                    sorted_steps.append(
                        (int(step), float(time), _dataset_precision(dataset))
                    )
                sorted_steps.sort(key=lambda item: item[0])
            else:
                sorted_steps = sorted(
                    (int(step), float(time), int(attribute_precision))
                    for step, time in timesteps.items()
                )

    return {
        "n_points": n_points_out,
        "topology_shape": topology_shape_out,
        "timesteps": sorted_steps,
        "point_precision": point_precision_out,
        "topology_precision": topology_precision_out,
    }


def _write_header(xdmf):
    xdmf.write('<?xml version="1.0" ?>\n')
    xdmf.write('<Xdmf Version="3.0">\n')
    xdmf.write('  <Domain>\n')
    xdmf.write('    <Grid CollectionType="Temporal" GridType="Collection" Name="Collection">\n')


def _write_footer(xdmf):
    xdmf.write('    </Grid>\n')
    xdmf.write('  </Domain>\n')
    xdmf.write('</Xdmf>\n')


def _write_geometry(
    xdmf, hdf_name: str, n_points: int, *, precision: int
):
    xdmf.write('        <Geometry Type="XYZ">\n')
    xdmf.write(
        f'          <DataItem Dimensions="{n_points} 3" DataType="Float" '
        f'Format="HDF" Precision="{precision}">{hdf_name}:/static/points</DataItem>\n'
    )
    xdmf.write('        </Geometry>\n')


def _write_topology(
    xdmf,
    hdf_name: str,
    topology_shape: tuple[int, ...] | None,
    *,
    n_points: int | None = None,
    precision: int = 8,
):
    # Write receivers without topology as a Polyvertex
    if topology_shape is None:
        if n_points is None:
            raise ValueError("n_points is required when topology is absent.")
        xdmf.write(f'        <Topology TopologyType="Polyvertex" NumberOfElements="{n_points}"/>\n')
        return

    # Cells of one type, shape (n_elem, n_node), or mixed cells, shape (n_item,)
    if len(topology_shape) == 2:
        n_elem, n_node = topology_shape
        topology_type = _topology_type_from_nodes(n_node)
        xdmf.write(f'        <Topology Type="{topology_type}" Dimensions="{n_elem}">\n')
        xdmf.write(
            f'          <DataItem Dimensions="{n_elem} {n_node}" DataType="Int" '
            f'Format="HDF" Precision="{precision}">{hdf_name}:/static/topology</DataItem>\n'
        )
    elif len(topology_shape) == 1:
        n_item = topology_shape[0]
        xdmf.write(f'        <Topology TopologyType="Mixed" Dimensions="{n_item}">\n')
        xdmf.write(
            f'          <DataItem Dimensions="{n_item}" DataType="Int" '
            f'Format="HDF" Precision="{precision}">{hdf_name}:/static/topology</DataItem>\n'
        )
    else:
        raise ValueError(f"Unsupported topology shape for XDMF: {topology_shape}")
    xdmf.write('        </Topology>\n')


def _write_scalar_attribute(xdmf, hdf_name: str, *, name: str, path: str, n_points: int, precision: int):
    _write_attribute(xdmf, hdf_name, name=name, path=path, shape=(n_points,), precision=precision)


def _write_attribute(
    xdmf,
    hdf_name: str,
    *,
    name: str,
    path: str,
    shape: tuple[int, ...],
    precision: int,
):
    attr_type = "Vector" if len(shape) == 2 and shape[1] == 3 else "Scalar"
    dims = " ".join(str(value) for value in shape)
    xdmf.write(f'        <Attribute Name="{name}" AttributeType="{attr_type}" Center="Node">\n')
    xdmf.write(
        f'          <DataItem Dimensions="{dims}" DataType="Float" '
        f'Format="HDF" Precision="{precision}">{hdf_name}:{path}</DataItem>\n'
    )
    xdmf.write('        </Attribute>\n')


def _topology_type_from_nodes(n_node: int):
    if n_node == 1:
        return "Polyvertex"
    if n_node == 2:
        return "Polyline"
    if n_node == 3:
        return "Triangle"
    if n_node == 4:
        return "Quadrilateral"
    if n_node == 8:
        return "Hexahedron"
    raise ValueError(
        f"Unsupported fixed-width XDMF topology with {n_node} nodes per element."
    )


def _dataset_precision(dataset: h5py.Dataset):
    return int(dataset.dtype.itemsize)


def _relative_hdf5_reference(hdf5_path: Path, xdmf_path: Path):
    relative = os.path.relpath(
        hdf5_path.expanduser().resolve(),
        start=xdmf_path.expanduser().resolve().parent,
    )
    return Path(relative).as_posix()


def _same_file_identity(first: Path, second: Path):
    first_resolved = first.expanduser().resolve()
    second_resolved = second.expanduser().resolve()
    if first_resolved == second_resolved:
        return True
    try:
        return first.exists() and second.exists() and os.path.samefile(first, second)
    except OSError:
        return False


def _validate_xdmf_paths(
    hdf5_path: Path,
    xdmf_path: Path,
    *,
    overwrite: bool,
):
    if _same_file_identity(hdf5_path, xdmf_path):
        raise XdmfInputOutputCollisionError(
            "XDMF output and HDF5 input are the same "
            f"file: {hdf5_path}."
        )
    if xdmf_path.exists() and not overwrite:
        raise XdmfOutputCollisionError(
            "XDMF output already exists: "
            f"{xdmf_path}."
        )


def _cleanup_xdmf_temporary(path: Path) -> None:

    try:
        path.unlink()
    except FileNotFoundError:
        return
    except OSError as exc:
        print(
            f"[aconeko] warning: could not remove XDMF temporary {path}: {exc}",
            file=sys.stderr,
        )


@contextmanager
def _atomic_xdmf_text(
    hdf5_path: Path,
    xdmf_path: Path,
    *,
    overwrite: bool,
):

    _validate_xdmf_paths(hdf5_path, xdmf_path, overwrite=overwrite)

    temporary_path = xdmf_path.with_name(
        f".{xdmf_path.name}.partial-{uuid4().hex}.tmp"
    )
    try:
        with temporary_path.open("x", encoding="utf-8") as stream:
            yield stream
        if overwrite:
            os.replace(temporary_path, xdmf_path)
        else:
            try:
                os.link(temporary_path, xdmf_path)
            except FileExistsError as exc:
                raise XdmfOutputCollisionError(
                    "XDMF output appeared during generation: "
                    f"{xdmf_path}."
                ) from exc
            _cleanup_xdmf_temporary(temporary_path)
    finally:
        _cleanup_xdmf_temporary(temporary_path)
