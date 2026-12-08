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
    hdf5_file_path: Path,
    xdmf_file_path: Path,
    *,
    n_points: int,
    topology_shape: tuple[int, ...] | None = None,
    timesteps: TimeMap,
    attribute_precision: int,
    hdf5_reference_name: str,
):
    """
    Writes the XDMF file of the receiver pressure in an HDF5 file.

    Parameters
    ----------
    hdf5_file_path : Path
        HDF5 file with static/points and the groups timestep_N.
    xdmf_file_path : Path
        XDMF file.
    n_points : int
        Number of receivers.
    topology_shape : tuple of int, optional
        Shape of static/topology.
    timesteps : dict
        Time of each timestep number N.
    attribute_precision : int
        Bytes per value of p_acou.
    hdf5_reference_name : str
        Name of the HDF5 file in the XDMF.
    """

    with _atomic_xdmf_text(hdf5_file_path, xdmf_file_path, overwrite=True) as xdmf:
        _write_header(xdmf)

        # One uniform grid per timestep with points, topology and p_acou
        for step, time_value in sorted(timesteps.items()):
            xdmf.write(f'      <Grid Name="Timestep_{step}" GridType="Uniform">\n')
            xdmf.write(f'        <Time Value="{time_value:.16e}"/>\n')
            # Points in float32 and topology in int64
            _write_geometry(xdmf, hdf5_reference_name, n_points, precision=4)
            _write_topology(xdmf, hdf5_reference_name, topology_shape, n_points=n_points, precision=8)
            xdmf.write('        <Attribute Name="p_acou" AttributeType="Scalar" Center="Node">\n')
            xdmf.write(
                f'          <DataItem Dimensions="{n_points}" DataType="Float" '
                f'Format="HDF" Precision="{attribute_precision}">{hdf5_reference_name}:/timestep_{step}/p_acou</DataItem>\n'
            )
            xdmf.write('        </Attribute>\n')
            xdmf.write('      </Grid>\n')

        _write_footer(xdmf)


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
    n_points: int,
    precision: int,
):
    # Write receivers without topology as a Polyvertex
    if topology_shape is None:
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
