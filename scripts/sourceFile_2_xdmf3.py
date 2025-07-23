#!/usr/bin/env python
import h5py
import sys
import os
import argparse

def generate_xdmf(hdf5_file_path):
    """
    Generates an XDMF file from an HDF5 file point cloud written by 
    Neko for visualization in Paraview including points, Polyvertex
    topology (with ellipsis shorthand), and vector/dataset attributes for each timestep.
    """
    xdmf_file_path = os.path.splitext(hdf5_file_path)[0] + '.xdmf'
    hdf_file_name  = os.path.basename(hdf5_file_path)

    with h5py.File(hdf5_file_path, 'r') as hdf, open(xdmf_file_path, 'w') as xdmf:
        num_points = hdf['/static/points'].shape[0]

        # Begin XDMF
        xdmf.write('<?xml version="1.0" ?>\n')
        xdmf.write('<Xdmf Version="3.0">\n')
        xdmf.write('  <Domain>\n')
        xdmf.write('    <Grid CollectionType="Temporal" GridType="Collection" Name="Collection">\n')

        # Find and sort timesteps
        timesteps = sorted(
            int(k.split('_')[1])
            for k in hdf.keys()
            if k.startswith('timestep_')
        )

        for t in timesteps:
            grp      = f'timestep_{t}'
            time_val = hdf[grp].attrs['time']
            dt_val   = hdf[grp].attrs['DT']

            xdmf.write(f'      <Grid Name="Timestep_{t}" GridType="Uniform">\n')
            xdmf.write(f'        <Time Value="{time_val}"/>\n')

            # Geometry (Points)
            xdmf.write('        <Geometry Type="XYZ">\n')
            xdmf.write(
                f'          <DataItem Dimensions="{num_points} 3" '
                f'DataType="Float" Format="HDF" Precision="4">'
                f'{hdf_file_name}:/static/points'
                f'</DataItem>\n'
            )
            xdmf.write('        </Geometry>\n')

            # Polyvertex Topology with ellipsis shorthand
            xdmf.write(
                f'        <Topology TopologyType="Polyvertex" NumberOfElements="{num_points}">\n'
            )
            xdmf.write(
                f'          <DataItem Format="XML" DataType="Int" Dimensions="{num_points}">\n'
            )
            xdmf.write(f'            0 1 2 3 ... {num_points-1}\n')
            xdmf.write('          </DataItem>\n')
            xdmf.write('        </Topology>\n')

            # Static Attributes
            for name, dims in [
                ("coordinate", f"{num_points} 3"),
                ("normals",    f"{num_points} 3"),
                ("area",       f"{num_points}")
            ]:
                atype = "Vector" if " " in dims else "Scalar"
                path  = "points" if name == "coordinate" else name
                xdmf.write(
                    f'        <Attribute Name="{name}" '
                    f'AttributeType="{atype}" Center="Node">\n'
                )
                xdmf.write(
                    f'          <DataItem Dimensions="{dims}" '
                    f'DataType="Float" Format="HDF" Precision="4">'
                    f'{hdf_file_name}:/static/{path}'
                    f'</DataItem>\n'
                )
                xdmf.write('        </Attribute>\n')

            # Time‐varying Attributes
            for data in ('p', 'p_dot'):
                xdmf.write(
                    f'        <Attribute Name="{data}" '
                    f'AttributeType="Scalar" Center="Node">\n'
                )
                xdmf.write(
                    f'          <DataItem Dimensions="{num_points}" '
                    f'DataType="Float" Format="HDF" Precision="4">'
                    f'{hdf_file_name}:/{grp}/{data}'
                    f'</DataItem>\n'
                )
                xdmf.write('        </Attribute>\n')

            xdmf.write('      </Grid>\n')

        xdmf.write('    </Grid>\n')
        xdmf.write('  </Domain>\n')
        xdmf.write('</Xdmf>\n')

def main():
    parser = argparse.ArgumentParser(description='Generate XDMF file from HDF5 file.')
    parser.add_argument('hdf5_file', type=str, help='Path to the HDF5 file')
    args = parser.parse_args()

    hdf5_file_path = args.hdf5_file
    if not os.path.isfile(hdf5_file_path):
        print(f"File {hdf5_file_path} not found.")
        sys.exit(1)

    generate_xdmf(hdf5_file_path)
    print(f"XDMF file generated: {os.path.splitext(hdf5_file_path)[0] + '.xdmf'}")

if __name__ == "__main__":
    main()
