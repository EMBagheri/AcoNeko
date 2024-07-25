import numpy as np
import h5py
from scipy.signal import butter, filtfilt
import argparse

class HDF5Filter:
    """
    A class to filter and/or interpolate pressure and pressure derivative datasets in an HDF5 file.

    Parameters
    ----------
    h5_filename : str
        Path to the HDF5 file.
    start : int
        Start timestep.
    end : int
        End timestep.
    stride : int, optional
        Stride for reading timesteps (default is 1).
    cutoff_frequency : float
        Cutoff frequency for the low-pass filter.
    interpolate : bool, optional
        Whether to interpolate the data to a uniform time vector (default is True).
    filter_data : bool, optional
        Whether to apply a low-pass filter to the data (default is True).
    """

    def __init__(self, h5_filename, start, end, cutoff_frequency, interpolate, filter_data, stride=1):
        self.h5_filename = h5_filename
        self.start = start
        self.end = end
        self.cutoff_frequency = cutoff_frequency
        self.interpolate = interpolate
        self.filter_data = filter_data
        self.stride = stride

    @staticmethod
    def butter_lowpass(cutoff, fs, order=5):
        """
        Design a Butterworth low-pass filter.

        Parameters
        ----------
        cutoff : float
            Cutoff frequency of the filter.
        fs : float
            Sampling frequency.
        order : int, optional
            Order of the filter (default is 5).

        Returns
        -------
        b, a : ndarray, ndarray
            Numerator (b) and denominator (a) polynomials of the IIR filter.
        """
        nyq = 0.5 * fs  # Nyquist Frequency
        normal_cutoff = cutoff / nyq
        b, a = butter(order, normal_cutoff, btype='low', analog=False)
        return b, a

    def butter_lowpass_filter(self, data, cutoff, fs, order=5):
        """
        Apply a Butterworth low-pass filter to the data.

        Parameters
        ----------
        data : ndarray
            Data to be filtered.
        cutoff : float
            Cutoff frequency of the filter.
        fs : float
            Sampling frequency.
        order : int, optional
            Order of the filter (default is 5).

        Returns
        -------
        y : ndarray
            Filtered data.
        """
        b, a = self.butter_lowpass(cutoff, fs, order=order)
        y = filtfilt(b, a, data, axis=0)  # Apply the filter to the signal
        return y

    def apply_temporal_filter(self):
        """
        Apply the Butterworth low-pass filter and/or interpolate the pressure and pressure derivative datasets
        in the HDF5 file.
        """
        # Open the original HDF5 file
        with h5py.File(self.h5_filename, 'r') as file:
            # Read and store static datasets
            static_data = {name: file[f'static/{name}'][:] for name in file['static'].keys()}
            
            # Prepare lists to hold time steps and datasets
            tau = []
            pressures = []
            pressure_derivatives = []
            
            # Read datasets
            for timestep in range(self.start, self.end + 1, self.stride):
                key = f'timestep_{timestep}'
                if key in file:
                    tau.append(file[key].attrs['time'])
                    pressures.append(file[key]['p'][:])
                    pressure_derivatives.append(file[key]['p_dot'][:])
                else:
                    print(f"Key {key} is not in the file")

            # Convert lists to numpy arrays for processing
            pressures = np.array(pressures)
            pressure_derivatives = np.array(pressure_derivatives)

            # Create uniform time vector if interpolation is enabled
            if self.interpolate:
                print("Interpolating the data")
                uniform_tau = np.linspace(tau[0], tau[-1], len(tau))
                dt = np.diff(uniform_tau).mean()  
                fs = 1.0 / dt

                # Interpolate pressures and pressure_derivatives to uniform time vector
                pressures = np.array([np.interp(uniform_tau, tau, p) for p in pressures.T]).T
                pressure_derivatives = np.array([np.interp(uniform_tau, tau, pd) for pd in pressure_derivatives.T]).T
                tau = uniform_tau
            else:
                dt = np.diff(tau).mean() 
                fs = 1.0 / dt

            # Filter the data if filtering is enabled
            if self.filter_data:
                print("Filtering pressure")
                pressures = self.butter_lowpass_filter(pressures, self.cutoff_frequency, fs)
                print("Filtering pressure derivative")
                pressure_derivatives = self.butter_lowpass_filter(pressure_derivatives, self.cutoff_frequency, fs) 

            # Write the processed data back to a new HDF5 file
            with h5py.File('processed_' + self.h5_filename, 'w') as processed_file:
                # Write static data back
                static_group = processed_file.create_group('static')
                for name, data in static_data.items():
                    static_group.create_dataset(name, data=data)

                num_steps = len(pressures)

                for i, timestep in enumerate(range(self.start, self.end + 1, self.stride)):
                    if i < num_steps:  # Check if i is within the valid index range
                        key = f'timestep_{timestep}'
                        timestep_group = processed_file.create_group(key)
                        timestep_group.create_dataset('p', data=pressures[i])
                        timestep_group.create_dataset('p_dot', data=pressure_derivatives[i])
                        timestep_group.attrs['time'] = tau[i]
                        timestep_group.attrs['DT'] = dt

                # Write the interpolated time and DT
                processed_file.create_dataset('tau', data=tau)
                processed_file.attrs['DT'] = dt

        print("Filtering and interpolation completed.")

# Example usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Filter and/or interpolate HDF5 data with a Butterworth low-pass filter.')
    parser.add_argument('h5_filename', type=str, help='Path to the HDF5 file')
    parser.add_argument('--start', type=int, required=True, help='Start timestep')
    parser.add_argument('--end', type=int, required=True, help='End timestep')
    parser.add_argument('--stride', type=int, default=1, help='Stride for reading timesteps')
    parser.add_argument('--cutoff_frequency', type=float, required=False, help='Cutoff frequency for the low-pass filter')
    parser.add_argument('--interpolate', action='store_true', help='Interpolate the data to a uniform time vector')
    parser.add_argument('--filter', action='store_true', help='Apply a low-pass filter to the data')
    
    args = parser.parse_args()

    # Determine if filtering or interpolation should be performed
    interpolate = args.interpolate
    filter_data = args.filter
    cutoff_frequency = args.cutoff_frequency if filter_data else None

    hdf5_filter = HDF5Filter(
        h5_filename=args.h5_filename,
        start=args.start,
        end=args.end,
        stride=args.stride,
        cutoff_frequency=cutoff_frequency,
        interpolate=interpolate,
        filter_data=filter_data
    )
    
    hdf5_filter.apply_temporal_filter()
    
    print(f"Processing complete. Processed data saved in 'processed_' + {args.h5_filename}")
