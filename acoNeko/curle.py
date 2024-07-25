import numpy as np
import h5py
import matplotlib.pyplot as plt
import sys
import argparse
import ast

class curle:
    """
    A class to process acoustic signals from HDF5 datasets and compute the pressure signal
    at a specified reciever location using Curle's acoustic analogy.

    Parameters
    ----------
    h5_filename : str
        The name of the HDF5 file containing the data.
    reciever_coords : list
        Coordinates of the reciever [x_rec, y_rec, z_rec].
    c : float
        Speed of sound.
    l_ref : float
        Reference length.
    u_ref : float
        Reference velocity.
    rho_ref: float
        Reference density
    min_corner : list
        Minimum corner coordinates of the bounding box [xMin, yMin, zMin].
    max_corner : list
        Maximum corner coordinates of the bounding box [xMax, yMax, zMax].
    start : int, optional
        Start timestep (default is 1).
    end : int, optional
        End timestep (default is the last timestep).
    stride : int, optional
        Stride for timesteps (default is 1).
    """

    def __init__(self, h5_filename, reciever_coords, c, l_ref, u_ref, rho_ref, min_corner, max_corner, start=1, end=None, stride=1):
        self.h5_filename = h5_filename
        self.x_rec, self.y_rec, self.z_rec = reciever_coords
        self.c = c
        self.l_ref = l_ref
        self.u_ref = u_ref
        self.rho_ref = rho_ref
        self.xMin, self.yMin, self.zMin = min_corner
        self.xMax, self.yMax, self.zMax = max_corner
        self.start = start
        self.end = end
        self.stride = stride
        self.time_signal = []
        self.tau = []
        self.DTau = []
        self.mask_domain = []

    def read_static_datasets(self):
        """
        Reads static datasets (points, normals, and area) from the HDF5 file.
        """
        with h5py.File(self.h5_filename, 'r') as file:
            self.x = np.array(file['static/points'][:, 0], dtype=np.float64)
            self.y = np.array(file['static/points'][:, 1], dtype=np.float64)
            self.z = np.array(file['static/points'][:, 2], dtype=np.float64)
            self.nx = np.array(file['static/normals'][:, 0], dtype=np.float64)
            self.ny = np.array(file['static/normals'][:, 1], dtype=np.float64)
            self.nz = np.array(file['static/normals'][:, 2], dtype=np.float64)
            self.ds = np.array(file['static/area'][:], dtype=np.float64)

    def compute_distance_and_angle(self):
        """
        Computes the distance and angle between the reciever and each point in the source domain.
        """
        r_vec = np.array([self.x_rec - self.x, self.y_rec - self.y, self.z_rec - self.z])
        n_vec = np.array([self.nx, self.ny, self.nz])
        self.r_mag = np.linalg.norm(r_vec, axis=0)
        self.n_mag = np.linalg.norm(n_vec, axis=0)
        self.cos_theta = np.einsum('ij,ij->j', r_vec, n_vec) / (self.r_mag * self.n_mag)

    def create_mask(self):
        """
        Creates a mask for the source domain based on the specified bounding box.
        """
        self.mask_domain = (
            (self.x >= self.xMin) & (self.x <= self.xMax) &
            (self.y >= self.yMin) & (self.y <= self.yMax) &
            (self.z >= self.zMin) & (self.z <= self.zMax)
        )
                
        if not np.any(self.mask_domain):
            print("Fatal error: The specified min_corner and max_corner yield an empty source domain")
            sys.exit(1)

    def calculate_surface_term(self, p, p_dot):
        """
        Calculates the surface terms required for Curle's analogy.

        Parameters
        ----------
        p : numpy.ndarray
            Pressure values at the surface.
        p_dot : numpy.ndarray
            Time derivative of the pressure values at the surface.

        Returns
        -------
        term1 : numpy.ndarray
            The first surface term.
        term2 : numpy.ndarray
            The second surface term.
        """
        term1 = (p_dot[self.mask_domain] * self.cos_theta[self.mask_domain] / (self.c * self.r_mag[self.mask_domain])) * self.ds[self.mask_domain]
        term2 = (p[self.mask_domain] * self.cos_theta[self.mask_domain] / (self.r_mag[self.mask_domain]**2)) * self.ds[self.mask_domain]

        # combined_terms = (
        # (p_dot[self.mask_domain] * self.cos_theta[self.mask_domain] / 
        # (self.c * self.r_mag[self.mask_domain])) * self.ds[self.mask_domain] +
        # (p[self.mask_domain] * self.cos_theta[self.mask_domain] / 
        # (self.r_mag[self.mask_domain]**2)) * self.ds[self.mask_domain]
        # )

        return term1, term2

    def find_advanced_time_index(self, tstar, radiation_time):
        """
        Finds the advanced time index for each radiation time.
        It iterates over the radiation_time and finds the index of
        reciever time (tstar) it falls right after.

        Parameters
        ----------
        tstar : numpy.ndarray
            Array of reciever times.
        radiation_time : numpy.ndarray
            Array of radiation times.

        Returns
        -------
        numpy.ndarray
            Array of advanced time indices.
        """
        #Initialize all with an invalid index
        invalid_index = - len(self.tau) - 1
        advancedTime_index = np.array([invalid_index] * len(radiation_time))

        #Iterate over the radiation_time and find the index of reciever time it falls right after
        for i, rt in enumerate(radiation_time):
            if rt > tstar[-1]:
                continue
            valid_indices = np.where(tstar < rt)[0]
            if valid_indices.size > 0:
                advancedTime_index[i] = valid_indices[-1]
        return advancedTime_index

    def get_interpolation_weights(self, tstar, radiation_time, advancedTime_index):
        """
        Gets the linear interpolation weights for each radiation time.

        Parameters
        ----------
        tstar : numpy.ndarray
            Array of reciever times.
        radiation_time : numpy.ndarray
            Array of radiation times.
        advancedTime_index : numpy.ndarray
            Array of advanced time indices.

        Returns
        -------
        numpy.ndarray
            Array of interpolation weights.
        """
        weights = np.zeros_like(radiation_time)
        for i, index in enumerate(advancedTime_index):
            if 0 <= index < len(tstar) - 1:
                weights[i] = (tstar[index + 1] - radiation_time[i]) / (tstar[index + 1] - tstar[index])
                if not 0 <= weights[i] <= 1:
                    print(f"Warning: Weight out of bounds at index {i}")
        return weights

    def create_tstar(self):
        """
        Creates the array of reciever times (tstar) based on the time attributes in the HDF5 file.
        """
        # print(f"self.start is {self.start},self.end is {self.end}, self.stride is {self.stride}")
        with h5py.File(self.h5_filename, 'r') as file:
            for timestep in range(self.start, self.end + 1, self.stride):
                key = f'timestep_{timestep}'
                if key in file:
                    self.tau.append(file[key].attrs['time'])
                    self.DTau.append(file[key].attrs['DT'])
                else:
                    print(f"key {key} is not in the file")
        tmin = np.min(self.r_mag) / self.c
        tmax = np.max(self.r_mag) / self.c

        #currently tmin, tmax is not used because of consistency for an arbitrary plane microphone arrays
        self.tstar = np.array(self.tau)

    def process_time_steps(self):
        """
        Processes time steps to compute the acoustic pressure signal at the reciever location.
        """
        self.read_static_datasets()
        self.compute_distance_and_angle()

        # if no input for the end time, take the last step in the HDF5 source file
        if self.end is None:
            with h5py.File(self.h5_filename, 'r') as file:
                self.end = max([int(key.split('_')[1]) for key in file.keys() if key.startswith('timestep_')])

        self.create_tstar()
        self.create_mask()

        #stores the (time,aco_pressure) signal at the reciever
        p_aco = np.zeros_like(self.tstar)

        radiation_time = self.tau[0] + self.r_mag[self.mask_domain] / self.c

        #for equidistant timesteps, advancedTime_index and weights remain the same
        advancedTime_index = self.find_advanced_time_index(self.tstar, radiation_time)
        weights = self.get_interpolation_weights(self.tstar, radiation_time, advancedTime_index)

        with h5py.File(self.h5_filename, 'r') as file:
            for count, timestep in enumerate(range(self.start, self.end + 1, self.stride)):
                key = f'timestep_{timestep}'
                if key in file:
                    pressure_dataset = file[key]['p'][:]
                    pressure_derivative_dataset = file[key]['p_dot'][:]

                    term1, term2 = self.calculate_surface_term(pressure_dataset, pressure_derivative_dataset)

                    # computing the linear interpolation contributions 
                    current_combined_contribution = weights  * (term1 + term2)
                    next_combined_contribution = (1-weights) * (term1 + term2)

                    # compute where the computations need to be inserted
                    current_timestep_indices = advancedTime_index + count
                    next_timestep_indices = current_timestep_indices + 1

                    # only interpolate if the index is in bounds
                    valid_current_bool = (current_timestep_indices >= 0) & (current_timestep_indices < len(p_aco))
                    valid_next_bool = (next_timestep_indices >= 0) & (next_timestep_indices < len(p_aco))
                    current_timestep_indices = current_timestep_indices[valid_current_bool]
                    next_timestep_indices = next_timestep_indices[valid_next_bool]

                    # add the linearly intepolated contributions at correct reciever timesteps
                    current_timestep_contrib = current_combined_contribution[valid_current_bool]
                    next_timestep_contrib = next_combined_contribution[valid_next_bool]

                    # add the linearly intepolated contributions at correct reciever timesteps
                    np.add.at(p_aco, current_timestep_indices, current_timestep_contrib)
                    np.add.at(p_aco, next_timestep_indices, next_timestep_contrib)


        # dimensionalize the time and the acoustic pressure
        self.tstar *= (self.l_ref/self.u_ref)
        p_aco *= (self.rho_ref*self.u_ref**2)/ (4 * np.pi)


        self.time_signal = list(zip(self.tstar, p_aco))
        return self.time_signal

    def plot_pressure_vs_time(self):
        """
        Plots the pressure signal versus time.

        Raises
        ------
        ValueError
            If no time signals are available to plot.
        """
        if not self.time_signal:
            raise ValueError("No time signals to plot. Please run process_time_steps first.")

        time = [ts[0] for ts in self.time_signal]
        p_aco = [ts[1] for ts in self.time_signal]

        plt.figure(figsize=(10, 6))
        plt.plot(time, p_aco, '-o', label='Acoustic Pressure Signal')
        plt.xlabel('Time [s]')
        plt.ylabel('Acoustic Pressure [pa]')
        title = f'Acoustic Pressure Signal vs. Time at reciever ({self.x_rec}, {self.y_rec}, {self.z_rec})'
        plt.title(title)

        plt.legend()
        plt.grid(True)
        plt.show()

def parse_vector(vector_str):
    """
    Parses a vector string in the format [x,y,z].

    Parameters
    ----------
    vector_str : str
        The vector string to parse.

    Returns
    -------
    list
        The parsed vector as a list of floats.
    """
    return ast.literal_eval(vector_str)

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description='Process acoustic signals using Curle\'s analogy.')
#     parser.add_argument('h5_filename', type=str, help='The HDF5 file containing the data.')
#     parser.add_argument('reciever', type=str, help='Reciever's coordinates in the format [x,y,z].')
#     parser.add_argument('speed_of_sound', type=float, help='Speed of sound.')
#     parser.add_argument('l_ref', type=float, help='Reference length.')
#     parser.add_argument('u_ref', type=float, help='Reference velocity.')
#     parser.add_argument('corner1', type=str, help='The first defining corner of the bounding box in the format [x,y,z].')
#     parser.add_argument('corner2', type=str, help='The second defining corner of the bounding box in the format [x,y,z].')
#     parser.add_argument('--start', type=int, default=1, help='Start timestep (default is 1).')
#     parser.add_argument('--end', type=int, default=None, help='End timestep (default is the last timestep).')
#     parser.add_argument('--stride', type=int, default=1, help='Stride for timesteps (default is 1).')

#     args = parser.parse_args()

#     reciever_coords = parse_vector(args.reciever)
#     min_corner = parse_vector(args.corner1)
#     max_corner = parse_vector(args.corner2)

#     # Create Curle object
#     curle_processor = Curle(args.h5_filename, reciever_coords, args.speed_of_sound, args.l_ref, args.u_ref, min_corner, max_corner, args.start, args.end, args.stride)

#     # Process time steps and plot the results
#     time_signal = curle_processor.process_time_steps()
#     curle_processor.plot_pressure_vs_time()
