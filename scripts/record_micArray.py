#!/usr/bin/env python
from mpi4py import MPI
import numpy as np
import h5py
import sys
import os
import argparse
import threading
import time
from acoNeko.curle import curle

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

def record_micArray(grid_filename, input_h5_filename, output_h5_filename, start, end, stride,
                    c, l_ref, u_ref, rho_ref, min_corner, max_corner, show_progress=True,
                    refresh_interval=15, parallel_IO=False):
    ensure_hdf5_structure(output_h5_filename, grid_filename, parallel_IO)

    # Open the grid file
    if parallel_IO:
        with h5py.File(grid_filename, 'r', driver='mpio', comm=comm) as grid_file:
            grid_data = grid_file['static/points'][:]
    else:
        with h5py.File(grid_filename, 'r') as grid_file:
            grid_data = grid_file['static/points'][:]

    num_points = len(grid_data)
    start_idx, end_idx = calculate_local_indices(num_points, rank, size)
    local_grid_data = grid_data[start_idx:end_idx]

    receiver_coords = np.array(local_grid_data)

    # Initialize curle processor
    curle_processor = curle(
        input_h5_filename,
        receiver_coords,
        c,
        l_ref,
        u_ref,
        rho_ref,
        min_corner,
        max_corner,
        start,
        end,
        stride
    )

    # Progress monitoring function to run in a separate thread
    def progress_monitor():
        start_time = time.time()
        if show_progress:
            while curle_processor.progress < 1.0:
                elapsed_time = time.time() - start_time
                estimated_total_time = elapsed_time / curle_processor.progress if curle_processor.progress > 0 else None
                remaining_time = estimated_total_time - elapsed_time if estimated_total_time else None

                progress_percentage = curle_processor.progress * 100
                elapsed_minutes = elapsed_time // 60
                elapsed_seconds = elapsed_time % 60
                remaining_minutes = (remaining_time // 60) if remaining_time else 'Unknown'
                remaining_seconds = (remaining_time % 60) if remaining_time else '0'

                print(f"Progress: {progress_percentage:.2f}% | Elapsed Time: {int(elapsed_minutes)}m {int(elapsed_seconds)}s | Remaining Time: {remaining_minutes}m {int(remaining_seconds)}s")

                time.sleep(refresh_interval)  # Check progress at the given interval

    if rank == 0 and show_progress:
        monitor_thread = threading.Thread(target=progress_monitor)
        monitor_thread.start()

    time_vector, signals = curle_processor.process_time_steps(batch_size=3)

    if rank == 0 and show_progress:
        monitor_thread.join()
        print(f"Preparing to write the results. Parallel write is set to {parallel_IO}")

    signals_array = np.array(signals)
    signals_array -= np.mean(signals_array, axis=1, keepdims=True)

    if parallel_IO:
        _write_hdf5_parallel(output_h5_filename, signals_array, time_vector, num_points, start_idx, end_idx)
    else:
        _write_hdf5_gather(output_h5_filename, signals_array, time_vector, num_points, start_idx, end_idx)

    comm.Barrier()

    if rank == 0:
        print("Finished writing the solution")
        generate_xdmf(output_h5_filename)

def _write_hdf5_parallel(output_h5_filename, signals_array, time_vector, num_points, start_idx, end_idx):
    """
    Writes the HDF5 file using parallel I/O.
    """
    comm.Barrier()

    # Open the HDF5 file in parallel mode
    with h5py.File(output_h5_filename, "a", driver='mpio', comm=comm) as f:
        # Ensure the timestep groups are created collectively
        num_timesteps = len(time_vector)
        for t in range(num_timesteps):
            group_name = f"timestep_{t+1}"
            if group_name not in f:
                group = f.create_group(group_name)
                group.attrs['time'] = time_vector[t]
                group.attrs['DT'] = time_vector[t] - time_vector[t - 1] if t > 0 else 0.0
            else:
                group = f[group_name]

            if 'p_acou' not in group:
                dset = group.create_dataset(
                    'p_acou',
                    shape=(num_points,),
                    dtype='float32'
                )
            else:
                dset = group['p_acou']

            dset[start_idx:end_idx] = signals_array[:, t]

    comm.Barrier()

def _write_hdf5_gather(output_h5_filename, signals_array, time_vector, num_points, start_idx, end_idx):
    """
    Writes the HDF5 file by gathering data on the root process.
    """
    acouField = {}
    for i in range(len(signals_array)):
        acouField[start_idx + i] = signals_array[i, :] 

    comm.barrier()

    gathered_acouFields = comm.gather(acouField, root=0)

    if rank == 0:
        print("Preparing to write the solution")
        merged_acouField = {key: value for d in gathered_acouFields for key, value in d.items()}

        with h5py.File(output_h5_filename, "a") as f:
            for t, timestep in enumerate(time_vector):
                group_name = f"timestep_{t+1}"
                if group_name not in f:
                    group = f.create_group(group_name)
                    data = [merged_acouField[gp][t] for gp in range(num_points)]
                    group.create_dataset("p_acou", data=data)
                    group.attrs['time'] = timestep
                    group.attrs['DT'] = timestep - time_vector[t - 1] if t > 0 else 0.0

    comm.barrier()

def ensure_hdf5_structure(output_h5_filename, grid_filename, parallel_IO):
    """
    Ensure the HDF5 file has the required structure.
    """
    if parallel_IO:
        file_args = {'driver': 'mpio', 'comm': comm}
    else:
        file_args = {}

    if rank == 0 or parallel_IO:
        if not os.path.exists(output_h5_filename):
            with h5py.File(grid_filename, 'r', **file_args) as grid_file:
                grid_points = grid_file['static/points'][:]
                topology = grid_file['static/topology'][:]
            with h5py.File(output_h5_filename, "w", **file_args) as f:
                f.create_dataset("static/points", data=grid_points)
                f.create_dataset("static/topology", data=topology)
        else:
            with h5py.File(output_h5_filename, "a", **file_args) as f:
                if "static/points" not in f or "static/topology" not in f:
                    with h5py.File(grid_filename, 'r', **file_args) as grid_file:
                        if "static/points" not in f:
                            grid_points = grid_file['static/points'][:]
                            f.create_dataset("static/points", data=grid_points)
                        if "static/topology" not in f:
                            topology = grid_file['static/topology'][:]
                            f.create_dataset("static/topology", data=topology)
    comm.barrier()

def calculate_local_indices(num_points, rank, size):
    """
    Calculate the start and end indices for the grid points each rank should process.
    Ensures a balanced distribution of grid points across ranks.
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

def generate_xdmf(hdf5_file_path):
    """
    Generates an XDMF file from an HDF5 file point cloud written by 
    Neko for visualization in Paraview including points, topology,
    and vector datasets for each timestep.
    """
    if rank != 0:
        return  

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
            for data_name in ['p_acou']:
                xdmf.write(f'        <Attribute Name="{data_name}" AttributeType="Scalar" Center="Node">\n')
                xdmf.write(f'          <DataItem Dimensions="{num_points}" DataType="Float" Format="HDF" Precision="4">{hdf_file_name}:/{timestep_group}/{data_name}</DataItem>\n')
                xdmf.write('        </Attribute>\n')

            xdmf.write('      </Grid>\n')

        xdmf.write('    </Grid>\n')
        xdmf.write('  </Domain>\n')
        xdmf.write('</Xdmf>\n')

def main():
    parser = argparse.ArgumentParser(description='Run acoNeko micArray recording with MPI.')
    parser.add_argument('grid_filename', type=str, help='Path to the grid HDF5 file')
    parser.add_argument('input_h5_filename', type=str, help='Path to the input HDF5 file')
    parser.add_argument('output_h5_filename', type=str, help='Path to the output HDF5 file')
    parser.add_argument('start', type=int, help='Start timestep')
    parser.add_argument('end', type=int, help='End timestep')
    parser.add_argument('stride', type=int, help='Stride between timesteps')
    parser.add_argument('c', type=float, help='Speed of sound')
    parser.add_argument('l_ref', type=float, help='Reference length scale')
    parser.add_argument('u_ref', type=float, help='Reference velocity scale')
    parser.add_argument('rho_ref', type=float, help='Reference density scale')
    parser.add_argument('min_corner', type=str, help='Minimum corner coordinates')
    parser.add_argument('max_corner', type=str, help='Maximum corner coordinates')
    parser.add_argument('show_progress', type=str, help='Show progress (true/false)')
    parser.add_argument('refresh_interval', type=int, help='Refresh interval in seconds to show progress')
    parser.add_argument('parallel_IO', type=str, help='Enable parallel HDF5 I/O')
    args = parser.parse_args()

    min_corner = eval(args.min_corner.replace('inf', 'float("inf")').replace('-inf', 'float("-inf")'))
    max_corner = eval(args.max_corner.replace('inf', 'float("inf")').replace('-inf', 'float("-inf")'))
    show_progress = args.show_progress.lower() == 'true'
    parallel_IO = args.parallel_IO.lower() == 'true'
    


    record_micArray(
        args.grid_filename,
        args.input_h5_filename,
        args.output_h5_filename,
        args.start,
        args.end,
        args.stride,
        args.c,
        args.l_ref,
        args.u_ref,
        args.rho_ref,
        min_corner,
        max_corner,
        show_progress,
        args.refresh_interval,
        parallel_IO
    )

if __name__ == "__main__":
    main()
