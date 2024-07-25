import h5py
import sys

def inspect_hdf5_file(file_path):
    """
    Inspect the data types of all datasets in an HDF5 file.

    Parameters
    ----------
    file_path : str
        The path to the HDF5 file.
    """
    def print_dataset_info(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(f"Dataset: {name}")
            print(f"Shape: {obj.shape}")
            print(f"Data type: {obj.dtype}")
            print("-" * 40)

    with h5py.File(file_path, 'r') as file:
        file.visititems(print_dataset_info)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python inspect_hdf5.py <hdf5_file>")
        sys.exit(1)

    hdf5_file_path = sys.argv[1]
    inspect_hdf5_file(hdf5_file_path)
