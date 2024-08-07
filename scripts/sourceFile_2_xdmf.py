#!/usr/bin/env python
import h5py
import sys
import os
import argparse

def generate_xdmf(hdf5_file_path):
    """
    Generates an XDMF file from an HDF5 file point cloud written by 
    Neko for visualization in Paraview including points, topology,
    and vector datasets for each timestep.
    """
    xdmf_file_path = os.path.splitext(hdf5_file_path)[0] + '.xdmf'
    hdf_file_name = os.path.basename(hdf5_file_path)
    with h5py.File(hdf5_file_path, 'r') as hdf, open(xdmf_file_path, 'w') as xdmf:
        num_points = hdf['/static/points'].shape[0]  
        topology_size = hdf['/static/topology'].size

        # Begin XDMF content
        xdmf.write('<?xml version="1.0" ?>\n')
        xdmf.write('<Xdmf Version="3.0">\n')
        xdmf.write('  <Domain>\n')
        xdmf.write('    <Grid CollectionType="Temporal" GridType="Collection" Name="Collection">\n')

        # Extract unique timestep numbers
        timestep_numbers = [int(key.split('_')[1]) for key in hdf.keys() if key.startswith('timestep_')]

        # Sort the timesteps to ensure correct ordering
        sorted_timesteps = sorted(timestep_numbers)

        # Iterate over sorted timesteps
        for timestep in sorted_timesteps:
            timestep_group = f'timestep_{timestep}'
            time_value = hdf[f'{timestep_group}'].attrs['time']
            dt_value = hdf[f'{timestep_group}'].attrs['DT']

            xdmf.write(f'      <Grid Name="Timestep_{timestep}" GridType="Uniform">\n')
            xdmf.write(f'        <Time Value="{time_value}"/>\n')
            
            # Geometry (Points)
            xdmf.write('        <Geometry Type="XYZ">\n')
            xdmf.write(f'          <DataItem Dimensions="{num_points} 3" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/static/points</DataItem>\n')
            xdmf.write('        </Geometry>\n')
            
            # Topology
            xdmf.write(f'        <Topology TopologyType="Mixed" Dimensions="{topology_size}">\n')
            xdmf.write(f'          <DataItem Dimensions="{topology_size}" DataType="Int" Format="HDF" Precision="8">{hdf_file_name}:/static/topology</DataItem>\n')
            xdmf.write('        </Topology>\n')
            
            # Attributes for static data
            xdmf.write(f'        <Attribute Name="coordinate" AttributeType="Vector" Center="Node">\n')
            xdmf.write(f'          <DataItem Dimensions="{num_points} 3" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/static/points</DataItem>\n')
            xdmf.write('        </Attribute>\n')

            xdmf.write(f'        <Attribute Name="normal" AttributeType="Vector" Center="Node">\n')
            xdmf.write(f'          <DataItem Dimensions="{num_points} 3" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/static/normals</DataItem>\n')
            xdmf.write('        </Attribute>\n')
            
            xdmf.write(f'        <Attribute Name="area" AttributeType="Scalar" Center="Node">\n')
            xdmf.write(f'          <DataItem Dimensions="{num_points}" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/static/area</DataItem>\n')
            xdmf.write('        </Attribute>\n')

            # Attributes for timestep data
            for data in ['p', 'p_dot']:
                xdmf.write(f'        <Attribute Name="{data}" AttributeType="Scalar" Center="Node">\n')
                xdmf.write(f'          <DataItem Dimensions="{num_points}" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/{timestep_group}/{data}</DataItem>\n')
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
