import numpy as np
import h5py
import matplotlib.pyplot as plt
import sys

class curle:
    """
    A class to process acoustic signals from HDF5 datasets and compute the pressure signal
    at specified receiver locations using Curle's acoustic analogy.

    Parameters
    ----------
    h5_filename : str
        The name of the HDF5 file containing the data.
    receiver_coords : ndarray
        Array of receiver coordinates of shape (N_receivers, 3).
    c : float
        Speed of sound.
    l_ref : float
        Reference length.
    u_ref : float
        Reference velocity.
    rho_ref : float
        Reference density.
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

    def __init__(self, h5_filename, receiver_coords, c, l_ref, u_ref, rho_ref,
                 min_corner, max_corner, start=1, end=None, stride=1):
        self.h5_filename = h5_filename
        self.receiver_coords = np.asarray(receiver_coords)
        self.c = c
        self.l_ref = l_ref
        self.u_ref = u_ref
        self.rho_ref = rho_ref
        self.xMin, self.yMin, self.zMin = min_corner
        self.xMax, self.yMax, self.zMax = max_corner
        self.start = start
        self.end = end
        self.stride = stride
        self.tau = []
        self.DTau = []
        self.tstar = []
        self.p_aco = None
        self.progress = 0

    def read_static_datasets(self):
        """
        Reads static datasets (points, normals, and area) from the HDF5 file.
        """
        with h5py.File(self.h5_filename, 'r') as file:
            self.points = file['static/points'][:]
            self.normals = file['static/normals'][:]
            self.ds = file['static/area'][:]

    def create_mask(self):
        """
        Creates a mask for the source domain based on the specified bounding box.
        """
        x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]
        self.mask_domain = (
            (x >= self.xMin) & (x <= self.xMax) &
            (y >= self.yMin) & (y <= self.yMax) &
            (z >= self.zMin) & (z <= self.zMax)
        )

        if not np.any(self.mask_domain):
            print("Fatal error: The specified min_corner and max_corner yield an empty source domain")
            sys.exit(1)

        # Apply the mask to reduce data size
        self.points = self.points[self.mask_domain]
        self.normals = self.normals[self.mask_domain]
        self.ds = self.ds[self.mask_domain]

        # Precompute source normals magnitude
        self.n_mag = np.linalg.norm(self.normals, axis=1)  # Shape: (N_points_masked,)

    def create_tstar(self):
        """
        Creates the array of receiver times (tstar) based on the time attributes in the HDF5 file.
        """
        with h5py.File(self.h5_filename, 'r') as file:
            timesteps = [int(key.split('_')[1]) for key in file.keys() if key.startswith('timestep_')]
            timesteps = sorted(timesteps)
            if self.end is None:
                self.end = timesteps[-1]
            for timestep in range(self.start, self.end + 1, self.stride):
                key = f'timestep_{timestep}'
                if key in file:
                    self.tau.append(file[key].attrs['time'])
                    self.DTau.append(file[key].attrs['DT'])
                else:
                    print(f"Key {key} is not in the file")
        self.tstar = np.array(self.tau)

    def process_time_steps(self, batch_size=None):
        """
        Processes time steps to compute the acoustic pressure signal at the receiver locations.
        """
        self.read_static_datasets()
        self.create_mask()
        self.create_tstar()

        num_receivers = len(self.receiver_coords)
        num_timesteps = len(self.tstar)
        self.p_aco = np.zeros((num_receivers, num_timesteps))
        completed_work = 0
    
        # Open HDF5 file once
        with h5py.File(self.h5_filename, 'r') as file:
            # Prepare list of timesteps
            timesteps = range(self.start, self.end + 1, self.stride)
            total_timesteps = len(timesteps)
            total_work = total_timesteps * num_receivers

            # Optionally process receivers in batches
            if batch_size is None:
                batch_size = num_receivers

            for batch_start in range(0, num_receivers, batch_size):
                batch_end = min(batch_start + batch_size, num_receivers)
                batch_indices = slice(batch_start, batch_end)

                # Batch receiver coordinates
                batch_receiver_coords = self.receiver_coords[batch_indices]

                # Compute distance and angle for the batch
                batch_r_mag, batch_cos_theta = self.compute_distance_and_angle_batch(batch_receiver_coords)

                # Compute radiation time
                batch_radiation_time = self.tau[0] + batch_r_mag / self.c  # Shape: (batch_size, N_points_masked)

                # Find advanced time indices and interpolation weights
                batch_advancedTime_index = self.find_advanced_time_index(self.tstar, batch_radiation_time)
                batch_weights = self.get_interpolation_weights(self.tstar, batch_radiation_time, batch_advancedTime_index)

                for count, timestep in enumerate(timesteps):
                    key = f'timestep_{timestep}'
                    if key in file:
                        pressure_dataset = file[key]['p'][:][self.mask_domain]
                        pressure_derivative_dataset = file[key]['p_dot'][:][self.mask_domain]

                        # Compute surface term for the batch
                        surface_term_batch = self.calculate_surface_term(
                            pressure_dataset, pressure_derivative_dataset,
                            batch_r_mag, batch_cos_theta
                        )

                        # Compute contributions
                        weight = batch_weights
                        current_contrib = weight * surface_term_batch
                        next_contrib = (1 - weight) * surface_term_batch

                        # Compute indices for accumulation
                        current_indices = batch_advancedTime_index + count
                        next_indices = current_indices + 1

                        # Accumulate contributions
                        for i in range(batch_end - batch_start):
                            valid_current = (current_indices[i, :] >= 0) & (current_indices[i, :] < num_timesteps)
                            valid_next = (next_indices[i, :] >= 0) & (next_indices[i, :] < num_timesteps)

                            np.add.at(self.p_aco[batch_start + i, :],
                                      current_indices[i, valid_current],
                                      current_contrib[i, valid_current])

                            np.add.at(self.p_aco[batch_start + i, :],
                                      next_indices[i, valid_next],
                                      next_contrib[i, valid_next])

                    else:
                        print(f"Key {key} is not in the file")
                    completed_work += (batch_end - batch_start)
                    self.progress = completed_work / total_work

        # Dimensionalize the time and the acoustic pressure
        self.tstar *= (self.l_ref / self.u_ref)
        self.p_aco *= (self.rho_ref * self.u_ref ** 2) / (4 * np.pi)

        return self.tstar, self.p_aco

    def compute_distance_and_angle_batch(self, receiver_coords):
        """
        Computes the distance and angle between the batch receivers and each point in the source domain.

        Parameters
        ----------
        receiver_coords : ndarray
            Receiver coordinates of shape (batch_size, 3).

        Returns
        -------
        batch_r_mag : ndarray
            Distance between receivers and source points, shape (batch_size, N_points_masked).
        batch_cos_theta : ndarray
            Cosine of the angle between source normals and vector from source points to receivers,
            shape (batch_size, N_points_masked).
        """
        # Source points and normals (masked)
        source_points = self.points  # Shape: (N_points_masked, 3)
        n_vec = self.normals  # Shape: (N_points_masked, 3)
        n_mag = self.n_mag    # Shape: (N_points_masked,)

        # Compute vectors from source points to receivers
        r_vec = receiver_coords[:, np.newaxis, :] - source_points[np.newaxis, :, :]  # Shape: (batch_size, N_points_masked, 3)
        r_mag = np.linalg.norm(r_vec, axis=2)  # Shape: (batch_size, N_points_masked)

        # Compute cos(theta)
        dot_product = np.einsum('rij,ij->ri', r_vec, n_vec)  # Shape: (batch_size, N_points_masked)
        cos_theta = dot_product / (r_mag * n_mag[np.newaxis, :])  # Shape: (batch_size, N_points_masked)

        return r_mag, cos_theta

    def calculate_surface_term(self, p, p_dot, r_mag, cos_theta):
        """
        Calculates the surface terms required for Curle's analogy.

        Parameters
        ----------
        p : ndarray
            Pressure at the source points, shape (N_points_masked,).
        p_dot : ndarray
            Time derivative of pressure at the source points, shape (N_points_masked,).
        r_mag : ndarray
            Distance between receivers and source points, shape (batch_size, N_points_masked).
        cos_theta : ndarray
            Cosine of the angle between source normals and vector from source points to receivers,
            shape (batch_size, N_points_masked).

        Returns
        -------
        curle_surface_term : ndarray
            Surface term contributions, shape (batch_size, N_points_masked).
        """
        c_inv = 1.0 / self.c
        term1 = p_dot * c_inv + p / r_mag  # Broadcasting over batch_size
        term2 = term1 * cos_theta
        curle_surface_term = term2 / r_mag  # Shape: (batch_size, N_points_masked)
        curle_surface_term *= self.ds[np.newaxis, :]  # Shape: (batch_size, N_points_masked)
        return curle_surface_term

    def find_advanced_time_index(self, tstar, radiation_time):
        """
        Finds the advanced time index for each radiation time.

        Parameters
        ----------
        tstar : ndarray
            Array of receiver times.
        radiation_time : ndarray
            Array of radiation times, shape (batch_size, N_points_masked).

        Returns
        -------
        idx : ndarray
            Advanced time indices, shape (batch_size, N_points_masked).
        """
        idx = np.searchsorted(tstar, radiation_time, side='right') - 1
        idx = np.clip(idx, 0, len(tstar) - 2)
        return idx

    def get_interpolation_weights(self, tstar, radiation_time, advancedTime_index):
        """
        Gets the linear interpolation weights for each radiation time.

        Parameters
        ----------
        tstar : ndarray
            Array of receiver times.
        radiation_time : ndarray
            Array of radiation times, shape (batch_size, N_points_masked).
        advancedTime_index : ndarray
            Advanced time indices, shape (batch_size, N_points_masked).

        Returns
        -------
        weights : ndarray
            Interpolation weights, shape (batch_size, N_points_masked).
        """
        t0 = tstar[advancedTime_index]
        t1 = tstar[advancedTime_index + 1]
        weights = (t1 - radiation_time) / (t1 - t0)
        weights = np.clip(weights, 0.0, 1.0)
        return weights

    def plot_pressure_vs_time(self):
        """
        Plots the acoustic pressure signals versus time for all receivers.
        """
        plt.figure(figsize=(10, 6))
        for i, time_signal in enumerate(self.p_aco):
            plt.plot(self.tstar, time_signal, label=f'Acoustic pressure at observer {i+1}')
        plt.xlabel('Time [s]')
        plt.ylabel('Acoustic Pressure [Pa]')
        plt.title('Acoustic Pressure Signals vs. Time')
        plt.legend()
        plt.grid(True)
        plt.show()

