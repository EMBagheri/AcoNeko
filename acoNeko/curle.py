import numpy as np
import h5py
import matplotlib.pyplot as plt
import sys
import argparse
import ast

class curle:
    """
    A class to process acoustic signals from HDF5 datasets and compute the pressure signal
    at a specified receiver location using Curle's acoustic analogy.

    Parameters
    ----------
    h5_filename : str
        The name of the HDF5 file containing the data.
    receiver_coords : list
        Coordinates of the receiver [x_rec, y_rec, z_rec].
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

    def __init__(self, h5_filename, receiver_coords, c, l_ref, u_ref, rho_ref, min_corner, max_corner, start=1, end=None, stride=1):
        self.h5_filename = h5_filename
        self.receiver_coords = receiver_coords
        self.c = c
        self.l_ref = l_ref
        self.u_ref = u_ref
        self.rho_ref = rho_ref
        self.xMin, self.yMin, self.zMin = min_corner
        self.xMax, self.yMax, self.zMax = max_corner
        self.start = start
        self.end = end
        self.stride = stride
        self.time_signals = []
        self.tau = []
        self.DTau = []
        self.mask_domain = []
        self.tstar = []
        self.p_aco = []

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
        Computes the distance and angle between the receiver and each point in the source domain.
        """
        n_vec = np.array([self.nx, self.ny, self.nz])
        self.n_mag = np.linalg.norm(n_vec, axis=0)

        num_receivers = len(self.receiver_coords)
        num_source_points = len(self.x)

        self.r_mag = np.zeros((num_receivers, num_source_points))
        self.cos_theta = np.zeros((num_receivers, num_source_points))

        for rec_idx, rec_coord in enumerate(self.receiver_coords):
            r_vec = np.array([rec_coord[0] - self.x, rec_coord[1] - self.y, rec_coord[2] - self.z])
            r_mag = np.linalg.norm(r_vec,  axis=0)
            cos_theta = np.einsum('ij,ij->j', r_vec, n_vec) / (r_mag * self.n_mag)
            self.r_mag[rec_idx,:] = r_mag
            self.cos_theta[rec_idx,:] = cos_theta

    def compute_distance_and_angle_(self):
        """
        Computes the distance and angle between the receiver and each point in the source domain.
        """

        n_vec = np.array([self.nx, self.ny, self.nz])
        self.n_mag = np.linalg.norm(n_vec, axis=0)

        num_receivers = len(self.receiver_coords)
        num_source_points = len(self.x)


        self.r_mag = np.zeros((num_receivers, num_source_points), dtype=np.float64, order='C')
        self.cos_theta = np.zeros((num_receivers, num_source_points), dtype=np.float64, order='C')


        for rec_idx, rec_coord in enumerate(self.receiver_coords):
            # Compute the receiver vector and ensure it's contiguous
            r_vec = np.ascontiguousarray(np.array([
                rec_coord[0] - self.x,
                rec_coord[1] - self.y,
                rec_coord[2] - self.z
            ], dtype=np.float64))

            # Compute magnitude and cos(theta), and ensure they're contiguous
            r_mag = np.ascontiguousarray(np.linalg.norm(r_vec, axis=0))
            cos_theta = np.ascontiguousarray(np.einsum('ij,ij->j', r_vec, n_vec) / (r_mag * self.n_mag))

            # Assign values to the slices
            self.r_mag[rec_idx, :] = r_mag
            self.cos_theta[rec_idx, :] = cos_theta

        # Ensure the final arrays are C-contiguous
        self.r_mag = np.ascontiguousarray(self.r_mag)
        self.cos_theta = np.ascontiguousarray(self.cos_theta)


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

    def calculate_surface_term(self, p, p_dot, rec_index):
        """
        Calculates the surface terms required for Curle's analogy.
        """
        c_inv = 1 / self.c
    
        curle_surface_term = (p_dot * c_inv + p / self.r_mag[rec_index,:]) * self.cos_theta[rec_index,:]
        curle_surface_term /= self.r_mag[rec_index,:]  
        curle_surface_term *= self.ds  
    
        return curle_surface_term


    def find_advanced_time_index(self, tstar, radiation_time):
        """
        Finds the advanced time index for each radiation time.
        It iterates over the radiation_time and finds the index of
        receiver time (tstar) it falls right after.

        Parameters
        ----------
        tstar : numpy.ndarray
            Array of receiver times.
        radiation_time : numpy.ndarray
            Array of radiation times.

        Returns
        -------
        numpy.ndarray
            Array of advanced time indices.
        """
        #Initialize all with an invalid index
        invalid_index = - len(self.tau) - 1
        advancedTime_index = np.full(radiation_time.shape, invalid_index)
        num_rec = self.receiver_coords.shape[0]  # Get the number of rows and columns

        #Iterate over the radiation_time and find the index of receiver time it falls right after
        for rec_idx in range(radiation_time.shape[0]):
            this_radation_time = radiation_time[rec_idx,:]
            for i, rt in enumerate(this_radation_time):
                if rt > tstar[-1]:
                    continue
                valid_indices = np.where(tstar < rt)[0]
                if valid_indices.size > 0:
                    advancedTime_index[rec_idx,i] = valid_indices[-1]
        return advancedTime_index

    def get_interpolation_weights(self, tstar, radiation_time, advancedTime_index):
        """
        Gets the linear interpolation weights for each radiation time.

        Parameters
        ----------
        tstar : numpy.ndarray
            Array of receiver times.
        radiation_time : numpy.ndarray
            Array of radiation times.
        advancedTime_index : numpy.ndarray
            Array of advanced time indices.

        Returns
        -------
        numpy.ndarray
            Array of interpolation weights.
        """
        weights = np.zeros_like(radiation_time, order='C')
        for rec_idx in range(radiation_time.shape[0]):
            for i, index in enumerate(advancedTime_index[rec_idx,:]):
                if 0 <= index < len(tstar) - 1:
                    weights[rec_idx,i] = (tstar[index + 1] - radiation_time[rec_idx,i]) / (tstar[index + 1] - tstar[index])
                    if not 0 <= weights[rec_idx,i] <= 1:
                        print(f"Warning: Weight out of bounds at index {i}")
        return weights

    def create_tstar(self):
        """
        Creates the array of receiver times (tstar) based on the time attributes in the HDF5 file.
        """
        with h5py.File(self.h5_filename, 'r') as file:
            for timestep in range(self.start, self.end + 1, self.stride):
                key = f'timestep_{timestep}'
                if key in file:
                    self.tau.append(file[key].attrs['time'])
                    self.DTau.append(file[key].attrs['DT'])
                else:
                    print(f"key {key} is not in the file")
        # tmin = np.min(self.r_mag) / self.c
        # tmax = np.max(self.r_mag) / self.c
        #currently tmin, tmax is not used because of consistency for an arbitrary plane microphone arrays

        self.tstar = np.array(self.tau)


    def apply_mask(self):
        
        self.ds = self.ds[self.mask_domain] 
        self.cos_theta = self.cos_theta[:, self.mask_domain]
        self.r_mag = self.r_mag[:, self.mask_domain]
        
        self.r_mag = np.ascontiguousarray(self.r_mag)
        self.cos_theta = np.ascontiguousarray(self.cos_theta)

    def process_time_steps(self):
        """
        Processes time steps to compute the acoustic pressure signal at the receiver location.
        """
        self.read_static_datasets()
        self.compute_distance_and_angle()

        # if no input for the end time, take the last step in the HDF5 source file
        if self.end is None:
            with h5py.File(self.h5_filename, 'r') as file:
                self.end = max([int(key.split('_')[1]) for key in file.keys() if key.startswith('timestep_')])

        self.create_tstar()
        self.create_mask()
        self.apply_mask()

        #storing the (time,aco_pressure) signal at the receiver
        num_receivers = len(self.receiver_coords)
        num_timesteps = len(self.tstar)
        self.p_aco = np.zeros((num_receivers,num_timesteps))

        radiation_time = self.tau[0] + self.r_mag/ self.c

        #for equidistant timesteps, advancedTime_index and weights remain the same
        advancedTime_index = self.find_advanced_time_index(self.tstar, radiation_time)
        weights = self.get_interpolation_weights(self.tstar, radiation_time, advancedTime_index)
        
        with h5py.File(self.h5_filename, 'r') as file:
            for count, timestep in enumerate(range(self.start, self.end + 1, self.stride)):
                key = f'timestep_{timestep}'
                if key in file:
                    
                    pressure_dataset = file[key]['p'][:]
                    pressure_derivative_dataset = file[key]['p_dot'][:]
                    masked_p = pressure_dataset[self.mask_domain]
                    masked_p_dot = pressure_derivative_dataset[self.mask_domain]
                    for rec_idx in range(num_receivers):

                        surface_term = self.calculate_surface_term(masked_p, masked_p_dot, rec_idx)

                        # computing the linear interpolation contributions
                        weight = weights[rec_idx,:]
                        current_combined_contribution = weight  * (surface_term)
                        next_combined_contribution = (1-weight) * (surface_term)

                        # compute where the computations need to be inserted
                        current_timestep_indices_list = advancedTime_index[rec_idx,:] + count
                        next_timestep_indices_list = current_timestep_indices_list + 1

                        # only interpolate if the index is in bounds
                        valid_current_bool = (current_timestep_indices_list >= 0) & (current_timestep_indices_list < num_timesteps)
                        valid_next_bool = (next_timestep_indices_list  >= 0) & (next_timestep_indices_list < num_timesteps)
                        current_timestep_indices = current_timestep_indices_list[valid_current_bool]
                        next_timestep_indices = next_timestep_indices_list[valid_next_bool]

                        # add the linearly intepolated contributions at correct receiver timesteps
                        current_timestep_contrib = current_combined_contribution[valid_current_bool]
                        next_timestep_contrib = next_combined_contribution[valid_next_bool]

                        # add the linearly intepolated contributions at correct receiver timesteps
                        np.add.at(self.p_aco[rec_idx,:], current_timestep_indices, current_timestep_contrib)
                        np.add.at(self.p_aco[rec_idx,:], next_timestep_indices, next_timestep_contrib)
                        print(f"finished processing the receiver at {self.receiver_coords[rec_idx,:]} for timestep {timestep}")

        # dimensionalize the time and the acoustic pressure
        self.tstar *= (self.l_ref/self.u_ref)
        self.p_aco *= (self.rho_ref*self.u_ref**2)/ (4 * np.pi)

        return self.tstar,self.p_aco

    def plot_pressure_vs_time(self):

        plt.figure(figsize=(10, 6))
        
        for i, time_signal in enumerate(self.p_aco):
            plt.plot(self.tstar, time_signal, '-o', label=f'Acoustic pressure at observer {i+1}')
        
        plt.xlabel('Time [s]')
        plt.ylabel('Acoustic Pressure [Pa]')
        plt.title('Acoustic Pressure Signals vs. Time')
        plt.legend()
        plt.grid(True)
        plt.show()
