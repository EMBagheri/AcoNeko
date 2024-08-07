#!/usr/bin/env python
import sys
import subprocess
import re
import h5py
import numpy as np
from tqdm import tqdm
from acoNeko.sim_config import sim_config
from acoNeko.filterAndInterpolate import HDF5Filter
from acoNeko.create_XDMF_sourceFile import generate_xdmf as generate_xdmf_source
from acoNeko.create_XDMF_micArray import generate_xdmf as generate_xdmf_micarray
from acoNeko.curle import curle
from acoNeko.create_micPlane import generate_plane_grid_with_topology, save_to_hdf5

def main(config_file):
    # Load the configuration
    config = sim_config(config_file)

    # Extract the simulation parameters
    sim_params = config.get_simulation_parameters()
    source_file = sim_params['source-file-name']
    processed_source_file = 'processed_' + source_file

    # Check if filtering or time interpolation is required
    filter_source = config.get_filter_source()
    time_interpolation = config.get_time_interpolation()

    if filter_source['enable'] or time_interpolation:
        if not all(key in filter_source for key in ['cutoff-frequency']):
            raise ValueError("filter-source requires 'cutoff-frequency' to be specified")
        hdf5_filter = HDF5Filter(
            h5_filename=source_file,
            start=sim_params['startstep'],
            end=sim_params['endStep'],
            cutoff_frequency=filter_source['cutoff-frequency'],
            interpolate=time_interpolation,
            filter_data=filter_source['enable'],    
            stride=sim_params['stride']
        )
        hdf5_filter.apply_temporal_filter()
        generate_xdmf_source(processed_source_file)
    else:
        generate_xdmf_source(source_file)

    # Check the microphone type
    mic_config = config.get_microphone_setup()
    mic_type = mic_config['type']
    
    if mic_type == 'point':
        point_config = mic_config['point']
        receiver_coords = np.array(point_config['receiver-coords'])
        curle_processor = curle(
            h5_filename=source_file if not filter_source['enable'] else processed_source_file,
            receiver_coords=receiver_coords,
            c=config.get_acoustic_parameters()['sound-speed'],
            l_ref=config.get_acoustic_parameters()['length-scale'],
            u_ref=config.get_acoustic_parameters()['velocity-scale'],
            rho_ref=config.get_acoustic_parameters()['density-scale'],
            min_corner=sim_params['min_corner'],
            max_corner=sim_params['max_corner'],
            start=sim_params['startstep'],
            end=sim_params['endStep'],
            stride=sim_params['stride']
        )
        time_vector, aco_pressure = curle_processor.process_time_steps()
        np.savez(point_config['output-name'], time_vector=time_vector, aco_pressure=aco_pressure)
        curle_processor.plot_pressure_vs_time()

    elif mic_type == 'mic-array':
        if mic_config['method'] == 'from-corners':
            mic_array_config = mic_config['from-corners']
            grid_points, topology = generate_plane_grid_with_topology(
                corner1=mic_array_config['corner-1'],
                corner2=mic_array_config['corner-2'],
                n_1=mic_array_config['n1'],
                n_2=mic_array_config['n2']
            )
            grid_filename = mic_array_config['output-name']
            save_to_hdf5(grid_filename, grid_points, topology)
        elif mic_config['method'] == 'from-existing-mesh':
            mic_array_config = mic_config['from-existing-mesh']
            grid_filename = mic_array_config['existing-mesh']
        else:
            raise ValueError("mic-array requires either 'from-corners' or 'from-existing-mesh'")

        num_mpi_ranks = mic_array_config['num-MPI-ranks']
        with h5py.File(grid_filename, 'r') as f:
            total_points = f['/static/points'].shape[0]
        cmd = [
            "mpirun",
            "-np", str(num_mpi_ranks),
            "python", "record_micArray.py",
            grid_filename,
            source_file if not filter_source['enable'] else processed_source_file,
            mic_array_config['output-name'],
            str(sim_params['startstep']),
            str(sim_params['endStep']),
            str(sim_params['stride']),
            str(config.get_acoustic_parameters()['sound-speed']),
            str(config.get_acoustic_parameters()['length-scale']),
            str(config.get_acoustic_parameters()['velocity-scale']),
            str(config.get_acoustic_parameters()['density-scale']),
            str(sim_params['min_corner']),
            str(sim_params['max_corner']),
            str(config.get_display_options()['show_progress']).lower()  # Ensure 'true' or 'false' as string
        ]
	
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True) as process:
            total_timesteps_to_process = (sim_params['endStep']-sim_params['startstep']+1)//sim_params['stride']
    
            progress_bar = tqdm(total=total_points*total_timesteps_to_process, desc="Total Computation Progress")
            processed_count = 0

            for stdout_line in process.stdout:
                if re.search(r"finished processing the receiver", stdout_line):
                    processed_count += 1
                    # Update the progress bar
                    progress_bar.n = processed_count
                    progress_bar.refresh()
                else:
                    # Print other output
                    print(stdout_line, end='')

            for stderr_line in process.stderr:
                print(stderr_line, end='')

            process.wait()  # Wait for the process to complete
            progress_bar.close()

        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)


    else:
        raise ValueError(f"Unknown microphone type: {mic_type}")


def read_stream(stream, print_prefix):
    for line in iter(stream.readline, ''):
        print(f"{print_prefix}{line}", end='')

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_acouNeko.py <config_file>")
        sys.exit(1)

    config_file = sys.argv[1]
    main(config_file)
