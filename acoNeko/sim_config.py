import h5py
import yaml
import numpy as np

class sim_config:
    def __init__(self, config_file):
        self.config_file = config_file
        self.load_config()
        self.set_defaults()

    def load_config(self):
        with open(self.config_file, 'r') as file:
            self.config = yaml.safe_load(file)

    def set_defaults(self):
        self.set_end_step()
        self.set_min_max_corners()
        self.set_stride()

    def set_end_step(self):
        if 'endStep' not in self.config['simulation'] or self.config['simulation']['endStep'] is None:
            with h5py.File(self.config['simulation']['source-file-name'], 'r') as f:
                timesteps = [int(key.split('_')[1]) for key in f.keys() if key.startswith('timestep_')]
                timesteps.sort()

                for ts in reversed(timesteps):
                    p_dot_path = f'timestep_{ts}/p_dot'
                    p_path = f'timestep_{ts}/p'

                    if p_dot_path in f and p_path in f and f[p_dot_path].shape == f[p_path].shape:
                        self.config['simulation']['endStep'] = ts
                        break
                    else:
                        print(f"Error: The data in timestep {ts} is corrupt.")

    def set_min_max_corners(self):
        if 'min_corner' not in self.config['simulation'] or self.config['simulation']['min_corner'] is None:
            self.config['simulation']['min_corner'] = [-np.inf, -np.inf, -np.inf]

        if 'max_corner' not in self.config['simulation'] or self.config['simulation']['max_corner'] is None:
            self.config['simulation']['max_corner'] = [np.inf, np.inf, np.inf]
    
    def set_stride(self):
        if 'stride' not in self.config['simulation']:
            self.config['simulation']['stride'] = 1

    def get_simulation_parameters(self):
        return self.config['simulation']

    def get_acoustic_parameters(self):
        return self.config['parameters']

    def get_time_interpolation(self):
        return self.config['time-interpolation']

    def get_filter_source(self):
        return self.config['filter-source']

    def get_microphone_setup(self):
        return self.config['microphone']

    def get_display_options(self):
        return self.config['display']


# # Example usage
# if __name__ == "__main__":
#     config = sim_config('config.yml')
#     print(config.get_simulation_parameters())
#     print(config.get_acoustic_parameters())
#     print(config.get_time_interpolation())
#     print(config.get_filter_source())
#     print(config.get_microphone_setup())
#     print(config.get_display_options())
