#!/usr/bin/env python
import sys
import subprocess
import re
import h5py
import numpy as np
from acoNeko.sim_config import sim_config
from acoNeko.filterAndInterpolate import HDF5Filter
from acoNeko.create_XDMF_sourceFile import generate_xdmf as generate_xdmf_source
from acoNeko.create_XDMF_micArray import generate_xdmf as generate_xdmf_micarray
from acoNeko.curle import curle
from acoNeko.create_micPlane import generate_plane_grid_with_topology, save_to_hdf5
import os
import argparse

def main():
    parser = argparse.ArgumentParser(description='Run acoNeko with a configuration file.')
    parser.add_argument('config_file', type=str, help='Path to the configuration file')
    args = parser.parse_args()

    config_file = args.config_file

    # Load the configuration
    config = sim_config(config_file)

    # Extract the simulation parameters
    sim_params = config.get_simulation_parameters()
    source_file = sim_params['source-file-name']
    processed_source_file = 'processed_' + source_file

    rotating_frame = config.get_rotating_frame()
    if rotating_frame is False:
        rotating_frame_enabled = False
        rotating_frame_omega = 0.0
        rotating_frame_axis = [0.0, 0.0, 1.0]
        rotating_frame_center = [0.0, 0.0, 0.0]
        rotating_frame_thickness = False
    else:
        rotating_frame_enabled = True
        rotating_frame_omega = rotating_frame['omega']
        rotating_frame_axis = rotating_frame['rotation-axis']
        rotating_frame_center = rotating_frame['rotation-center']
        rotating_frame_thickness = rotating_frame['thickness-noise']

    # Check if filtering or time interpolation is required
    filter_source = config.get_filter_source()
    time_interpolation = config.get_time_interpolation()

    if filter_source['enable'] or time_interpolation:
        if not all(key in filter_source for key in ['cutoff-frequency']):
            raise ValueError("filter-source requires 'cutoff-frequency' to be specified")
        print(f"Performing temporal resampling")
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

    # Check the microphone type
    mic_config = config.get_microphone_setup()
    mic_type = mic_config['type']
    parallel_IO = mic_config['parallel-IO']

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
            stride=sim_params['stride'],
            rotating_frame=rotating_frame_enabled,
            omega=rotating_frame_omega,
            rotation_axis=rotating_frame_axis,
            rotation_center=rotating_frame_center,
            thickness=rotating_frame_thickness
        )
        time_vector, aco_pressure = curle_processor.process_time_steps()
        np.savez(
            point_config['output-name'],
            time_vector=time_vector,
            aco_pressure=aco_pressure,
            configFile=point_config
        )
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

        cmd = [
            "stdbuf", "-oL", "-eL",
            "mpirun",
            "-np", str(num_mpi_ranks),
            "record_micArray",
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
            str(config.get_display_options()['show_progress']).lower(),
            str(config.get_display_options()['refresh_interval']),
            str(parallel_IO).lower()
        ]

        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1, universal_newlines=True) as process:

            for stdout_line in process.stdout:
                print(stdout_line, end='')
                sys.stdout.flush()

            for stderr_line in process.stderr:
                print(stderr_line, end='')
                sys.stdout.flush()

        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)

    else:
        raise ValueError(f"Unknown microphone type: {mic_type}")

if __name__ == "__main__":
    main()
