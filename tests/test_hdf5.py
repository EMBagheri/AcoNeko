#!/usr/bin/env python
import h5py
import sys
import argparse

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

def main():
    parser = argparse.ArgumentParser(description='Inspect the data types of all datasets in an HDF5 file.')
    parser.add_argument('hdf5_file', type=str, help='Path to the HDF5 file')
    args = parser.parse_args()

    inspect_hdf5_file(args.hdf5_file)

if __name__ == "__main__":
    main()
