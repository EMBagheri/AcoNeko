#!/usr/bin/env python
from mpi4py import MPI
import numpy as np
import h5py
import os
import sys
from acoNeko.curle import curle


comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def generate_xdmf(hdf5_file_path):
    """
    Generates an XDMF file from an HDF5 file point cloud written by 
    Neko for visualization in Paraview including points, topology,
    and vector datasets for each timestep.
    """
    xdmf_file_path = os.path.splitext(hdf5_file_path)[0] + '.xdmf'
    hdf_file_name = os.path.basename(hdf5_file_path)
    with h5py.File(hdf5_file_path, 'r') as hdf, open(xdmf_file_path, 'w') as xdmf:
        print(f"xdmf_file_path is {xdmf_file_path} and hdf_file_name is {hdf_file_name}")
        num_points = hdf['/static/points'].shape[0]  
        topology_shape = hdf['static/topology'].shape
        topology_size = topology_shape[0]
        topology_elements = topology_shape[1]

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
            xdmf.write(f'           <Topology Type="Quadrilateral" Dimensions="{topology_size}">\n')
            xdmf.write(f'             <DataItem Dimensions="{topology_size} {topology_elements}" DataType="Int" Format="HDF" Precision="8">{hdf_file_name}:/static/topology</DataItem>\n')
            xdmf.write('            </Topology>\n')
            

            # Attributes for timestep data
            for data in ['p_acou']:
                xdmf.write(f'        <Attribute Name="p_aco" AttributeType="Scalar" Center="Node">\n')
                xdmf.write(f'          <DataItem Dimensions="{num_points}" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/{timestep_group}/p_acou</DataItem>\n')
                xdmf.write('        </Attribute>\n')

            xdmf.write('      </Grid>\n')

        xdmf.write('    </Grid>\n')
        xdmf.write('  </Domain>\n')
        xdmf.write('</Xdmf>\n')

# deprecated
# def generate_xdmf(hdf5_file_path):
#     """
#     Generates an XDMF file from an HDF5 file for visualization in Paraview.

#     Parameters
#     ----------
#     hdf5_file_path : str
#         Path to the HDF5 file.
#     """
#     xdmf_file_path = os.path.splitext(hdf5_file_path)[0] + '.xdmf'
#     hdf_file_name = os.path.basename(hdf5_file_path)
#     with h5py.File(hdf5_file_path, 'r') as hdf, open(xdmf_file_path, 'w') as xdmf:
#         num_points = hdf['static/points'].shape[0]
#         topology_shape = hdf['static/topology'].shape
#         topology_size = topology_shape[0]
#         topology_elements = topology_shape[1]

#         xdmf.write('<?xml version="1.0" ?>\n')
#         xdmf.write('<Xdmf Version="3.0">\n')
#         xdmf.write('  <Domain>\n')
#         xdmf.write('    <Grid CollectionType="Temporal" GridType="Collection" Name="Collection">\n')

#         timestep_numbers = set()
#         for key in hdf.keys():
#             if key.startswith('timestep_'):
#                 timestep_number = int(key.split('_')[-1])
#                 timestep_numbers.add(timestep_number)

#         sorted_timesteps = sorted(timestep_numbers)

#         for timestep in sorted_timesteps:
#             timestep_group = f'timestep_{timestep}'
#             group = hdf[timestep_group]
#             time_value = group.attrs['time']

#             xdmf.write('      <Grid CollectionType="None" GridType="Collection" Name="Collection">\n')
#             xdmf.write(f'        <Grid Name="points">\n')
#             xdmf.write(f'          <Time Value="{time_value}"/>\n')
#             xdmf.write('            <Geometry Type="XYZ">\n')
#             xdmf.write(f'             <DataItem Dimensions="{num_points} 3" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/static/points</DataItem>\n')
#             xdmf.write('            </Geometry>\n')
#             xdmf.write(f'           <Topology Type="Quadrilateral" Dimensions="{topology_size}">\n')
#             xdmf.write(f'             <DataItem Dimensions="{topology_size} {topology_elements}" DataType="Int" Format="HDF" Precision="8">{hdf_file_name}:/static/topology</DataItem>\n')
#             xdmf.write('            </Topology>\n')
#             xdmf.write(f'           <Attribute Name="acouPressure" AttributeType="Scalar" Center="Node">\n')
#             xdmf.write(f'             <DataItem Dimensions="{num_points}" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/{timestep_group}/p_acou</DataItem>\n')
#             xdmf.write('            </Attribute>\n')
#             xdmf.write('          </Grid>\n')
#             xdmf.write('        </Grid>\n')
#         xdmf.write('     </Grid>\n')
#         xdmf.write('  </Domain>\n')
#         xdmf.write('</Xdmf>\n')

def calculate_local_indices(num_points, rank, size):
    """
    Calculate the start and end indices for the grid points each rank should process.
    Ensures a balanced distribution of grid points across ranks.

    Parameters
    ----------
    num_points : int
        Total number of points.
    rank : int
        Rank of the current MPI process.
    size : int
        Total number of MPI processes.

    Returns
    -------
    start_idx : int
        Start index for the current rank.
    end_idx : int
        End index for the current rank.
    """
    base_share = num_points // size
    extra_data = num_points % size

    if rank < extra_data:
        start_idx = rank * (base_share + 1)
        end_idx = start_idx + base_share + 1
    else:
        start_idx = rank * base_share + extra_data
        end_idx = start_idx + base_share

    return start_idx, end_idx

def ensure_hdf5_structure(output_h5_filename, grid_filename):
    """
    Ensure the HDF5 file has the required structure.

    Parameters
    ----------
    output_h5_filename : str
        Path to the output HDF5 file.
    grid_filename : str
        Path to the grid file.
    """
    if rank == 0:
        if not os.path.exists(output_h5_filename):
            with h5py.File(grid_filename, 'r') as grid_file:
                grid_points = grid_file['static/points'][:]
                topology = grid_file['static/topology'][:]
            with h5py.File(output_h5_filename, "w") as f:
                f.create_dataset("static/points", data=grid_points)
                f.create_dataset("static/topology", data=topology)
        else:
            with h5py.File(output_h5_filename, "a") as f:
                if "static/points" not in f or "static/topology" not in f:
                    with h5py.File(grid_filename, 'r') as grid_file:
                        if "static/points" not in f:
                            grid_points = grid_file['static/points'][:]
                            f.create_dataset("static/points", data=grid_points)
                        if "static/topology" not in f:
                            topology = grid_file['static/topology'][:]
                            f.create_dataset("static/topology", data=topology)
    comm.barrier()

def record_micArray(grid_filename, input_h5_filename, output_h5_filename, start, end, stride, c, l_ref, u_ref, rho_ref, min_corner, max_corner, show_progress=True):
    ensure_hdf5_structure(output_h5_filename, grid_filename)

    with h5py.File(grid_filename, 'r') as grid_file:
        grid_data = grid_file['static/points'][:]

    num_points = len(grid_data)

    start_idx, end_idx = calculate_local_indices(num_points, rank, size)
    local_grid_data = grid_data[start_idx:end_idx]
    print(f"Rank {rank}: Processing {len(local_grid_data)} grid points from index {start_idx} to {end_idx}.")

    acouField = {}
    time_vector = None


    for i, grid_point in enumerate(local_grid_data):
        x_obs, y_obs, z_obs = grid_point
        curle_processor = curle(input_h5_filename, [x_obs, y_obs, z_obs], c, l_ref, u_ref, rho_ref, min_corner, max_corner, start, end, stride)
        time_signals = curle_processor.process_time_steps()

        if time_vector is None:
            time_vector, signals = zip(*time_signals)
        else:
            _, signals = zip(*time_signals)

        signals_array = np.array(signals)
        signals_array -= np.mean(signals_array)
        acouField[start_idx + i] = signals_array  # Ensure global indexing
        print(f"Rank {rank} processed grid point {start_idx + i}")
            
    comm.barrier()

    # print(f"before gathered_acouFields")
    gathered_acouFields = comm.gather(acouField, root=0)

    if rank == 0:
        merged_acouField = {key: value for d in gathered_acouFields for key, value in d.items()}

        #print(f"Merged acouField keys: {sorted(merged_acouField.keys())}")

        with h5py.File(output_h5_filename, "a") as f:
            for t, timestep in enumerate(time_vector):
                group_name = f"timestep_{t+1}"
                if group_name not in f:
                    group = f.create_group(group_name)
                    #print(f"Processing timestep {t}")
                    data = [merged_acouField[gp][t] for gp in range(num_points)]
                    group.create_dataset("p_acou", data=data)
                    group.attrs['time'] = timestep
                    group.attrs['DT'] = timestep - time_vector[t - 1] if t > 0 else 0.0

        generate_xdmf(output_h5_filename)


if __name__ == "__main__":
    if len(sys.argv) < 13:
        print("Usage: mpirun -np <num_processes> python record_micArray.py <grid_file.h5> <input_h5_filename> <output_h5_filename> <start> <end> <stride> <c> <l_ref> <u_ref> <min_corner> <max_corner> <show_progress>")
        sys.exit(1)

    grid_filename = sys.argv[1]
    input_h5_filename = sys.argv[2]
    output_h5_filename = sys.argv[3]
    start = int(sys.argv[4])
    end = int(sys.argv[5])
    stride = int(sys.argv[6])
    c = float(sys.argv[7])
    l_ref = float(sys.argv[8])
    u_ref = float(sys.argv[9])
    rho_ref = float(sys.argv[10])

    min_corner = sys.argv[11].replace('inf', 'float("inf")').replace('-inf', 'float("-inf")')
    max_corner = sys.argv[12].replace('inf', 'float("inf")').replace('-inf', 'float("-inf")')

    min_corner = eval(min_corner)
    max_corner = eval(max_corner)

    show_progress = sys.argv[13].lower() == 'true'

    record_micArray(grid_filename, input_h5_filename, output_h5_filename, start, end, stride, c, l_ref, u_ref, rho_ref, min_corner, max_corner, show_progress)
