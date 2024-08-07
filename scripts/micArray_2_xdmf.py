#!/usr/bin/env python
import h5py
import sys
import os
import argparse

def generate_xdmf(hdf5_file_path):
    """
    Generates an XDMF file from an HDF5 file for visualization in Paraview.
    This includes points, topology, and vector datasets for each timestep if available.

    Parameters:
    hdf5_file_path (str): The path to the HDF5 file.
    """
    xdmf_file_path = os.path.splitext(hdf5_file_path)[0] + '.xdmf'
    hdf_file_name = os.path.basename(hdf5_file_path)
    
    with h5py.File(hdf5_file_path, 'r') as hdf, open(xdmf_file_path, 'w') as xdmf:
        num_points = hdf['static/points'].shape[0]
        topology_dims = hdf['static/topology'].shape

        # Begin XDMF content
        xdmf.write('<?xml version="1.0" ?>\n')
        xdmf.write('<Xdmf Version="3.0">\n')
        xdmf.write('  <Domain>\n')
        xdmf.write('    <Grid CollectionType="Temporal" GridType="Collection" Name="Collection">\n')

        # Extract unique timestep numbers
        timestep_numbers = []
        for key in hdf.keys():
            if key.startswith('timestep_'):
                try:
                    timestep_number = int(key.split('_')[1])
                    timestep_numbers.append(timestep_number)
                except ValueError:
                    continue

        # Sort the timesteps to ensure correct ordering
        sorted_timesteps = sorted(timestep_numbers)

        if sorted_timesteps:
            for timestep in sorted_timesteps:
                timestep_group = f'timestep_{timestep}'
                dataset = hdf[timestep_group]
                time_value = dataset.attrs['time']

                xdmf.write('      <Grid CollectionType="None" GridType="Uniform" Name="Grid">\n')
                xdmf.write(f'        <Time Value="{time_value}"/>\n')
                
                xdmf.write('        <Geometry Type="XYZ">\n')
                xdmf.write(f'          <DataItem Dimensions="{num_points} 3" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/static/points</DataItem>\n')
                xdmf.write('        </Geometry>\n')
                
                xdmf.write(f'        <Topology TopologyType="Quadrilateral" NumberOfElements="{topology_dims[0]}">\n')
                xdmf.write(f'          <DataItem Dimensions="{topology_dims[0]} {topology_dims[1]}" DataType="Int" Format="HDF" Precision="8">{hdf_file_name}:/static/topology</DataItem>\n')
                xdmf.write('        </Topology>\n')
                
                xdmf.write(f'        <Attribute Name="p_acou" AttributeType="Scalar" Center="Node">\n')
                xdmf.write(f'          <DataItem Dimensions="{num_points}" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/{timestep_group}/p_acou</DataItem>\n')
                xdmf.write('        </Attribute>\n')

                xdmf.write('      </Grid>\n')
        else:
            xdmf.write('      <Grid CollectionType="None" GridType="Uniform" Name="Grid">\n')
            
            xdmf.write('        <Geometry Type="XYZ">\n')
            xdmf.write(f'          <DataItem Dimensions="{num_points} 3" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/static/points</DataItem>\n')
            xdmf.write('        </Geometry>\n')
            
            xdmf.write(f'        <Topology TopologyType="Quadrilateral" NumberOfElements="{topology_dims[0]}">\n')
            xdmf.write(f'          <DataItem Dimensions="{topology_dims[0]} {topology_dims[1]}" DataType="Int" Format="HDF" Precision="8">{hdf_file_name}:/static/topology</DataItem>\n')
            xdmf.write('        </Topology>\n')
            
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
