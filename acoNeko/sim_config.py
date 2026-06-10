import h5py
import yaml
import numpy as np

class sim_config:
    def __init__(self, config_file):
        self.config_file = config_file
        self.load_config()
        if 'simulation' in self.config:
            self.set_defaults()

    def load_config(self):
        with open(self.config_file, 'r') as file:
            self.config = yaml.safe_load(file)

    def set_defaults(self):
        self.set_end_step()
        self.set_min_max_corners()
        self.set_stride()
        self.set_rotating_frame_defaults()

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

    def set_rotating_frame_defaults(self):
        sim = self.config['simulation']

        if 'rotating_frame' not in sim or sim['rotating_frame'] is None:
            sim['rotating_frame'] = False
            return

        rf = sim['rotating_frame']

        if 'omega' not in rf:
            rf['omega'] = 0.0
        if 'rotation-axis' not in rf or rf['rotation-axis'] is None:
            rf['rotation-axis'] = [0.0, 0.0, 1.0]
        if 'rotation-center' not in rf or rf['rotation-center'] is None:
            rf['rotation-center'] = [0.0, 0.0, 0.0]
        if 'thickness-noise' not in rf:
            rf['thickness-noise'] = False

    def get_simulation_parameters(self):
        return self.config['simulation']

    def get_rotating_frame(self):
        return self.config['simulation'].get('rotating_frame', False)

    def get_acoustic_parameters(self):
        return self.config['parameters']

    def get_time_interpolation(self):
        return self.config['time-interpolation']

    def get_filter_source(self):
        return self.config['filter-source']

    def get_microphone_setup(self):
        mic_setup = self.config['microphone']
        mic_type = mic_setup['type']
        if mic_type == 'point':
            receiver_coords = np.array(mic_setup['point']['receiver-coords'])
            mic_setup['point']['receiver-coords'] = receiver_coords
        
        if 'parallel-IO' not in self.config['microphone']:
           self.config['microphone']['parallel-IO'] = 'no'

        return mic_setup

    def get_display_options(self):
        if 'refresh_interval' not in self.config['display']:
           self.config['display']['refresh_interval'] = 15
        return self.config['display']

    def get_concatenate_source_config(self):
        return self.config.get('concatenate-source', None)
