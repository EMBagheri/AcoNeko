#!/usr/bin/env python
import h5py
import sys
import os
import argparse
from acoNeko.sim_config import sim_config

def get_first_time(file_path):
    """Return the time attribute of the first timestep (timestep_1) in the HDF5 file."""
    with h5py.File(file_path, 'r') as f:
        group = f.get('timestep_1')
        if group is None:
            raise ValueError(f"File {file_path} does not contain 'timestep_1'.")
        return group.attrs['time']

def main():
    parser = argparse.ArgumentParser(
        description='Concatenate HDF5 files based on time attributes of timestep groups.')
    parser.add_argument('config_file', type=str,
                        help='Path to the concatenation configuration YAML file')
    args = parser.parse_args()
    
    # Load the configuration using sim_config
    config_obj = sim_config(args.config_file)
    concat_config = config_obj.get_concatenate_source_config()
    
    if concat_config is None:
        print("Error: No 'concatenate-source' section found in the configuration file.")
        sys.exit(1)
        
    source_files = concat_config.get('source-file-names')
    output_file = concat_config.get('output-file-name')
    
    if not source_files or not output_file:
        print("Error: Config must specify both 'source-file-names' and 'output-file-name'.")
        sys.exit(1)
        
    # Determine the first timestep time for each file, always take overlaping data from the next file
    first_times = []
    for file in source_files:
        try:
            t = get_first_time(file)
            first_times.append(t)
        except Exception as e:
            print(f"Error reading first timestep time from {file}: {e}")
            sys.exit(1)
    
    # Open the output HDF5 file for writing
    with h5py.File(output_file, 'w') as fout:
        # Copy the 'static' group from the first file into the output file
        with h5py.File(source_files[0], 'r') as f0:
            f0.copy('static', fout, 'static')
        
        output_timestep = 1
        num_files = len(source_files)
        
        # Loop over each source file in order
        for i, src_file in enumerate(source_files):
            # Determine the threshold: first timestep time of the next file (or infinity if last file)
            next_file_first_time = first_times[i+1] if i+1 < num_files else float('inf')
            with h5py.File(src_file, 'r') as fin:
                # Gather all timestep groups and sort them numerically
                timestep_keys = [key for key in fin.keys() if key.startswith('timestep_')]
                timestep_keys.sort(key=lambda x: int(x.split('_')[1]))
                
                for ts_key in timestep_keys:
                    group = fin[ts_key]
                    current_time = group.attrs['time']
                    # Copy the group if current_time is less than the next file's first timestep time
                    if current_time < next_file_first_time:
                        out_group_name = f"timestep_{output_timestep}"
                        fin.copy(ts_key, fout, out_group_name)
                        print(f"copying {ts_key} from file {src_file} with time {current_time} to {out_group_name} of the output file {output_file}")
                        output_timestep += 1
                    else:
                        # When we reach a timestep that overlaps, we stop processing this file
                        # and proceed with the next file.
                        break
                        
    print(f"Concatenation complete. Output file: {output_file}")

if __name__ == "__main__":
    main()

