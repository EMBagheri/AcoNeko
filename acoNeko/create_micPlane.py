import numpy as np
import argparse
import h5py
import ast

def generate_plane_grid_with_topology(corner1, corner2, n_1, n_2):
    """
    Generates a grid of points on a 2D plane in 3D space aligned with the
    coordinate system, together with a topology vector that maps quadrilateral
    elements to their corner points.

    Parameters:
    - corner1 (list of float): The first defining corner of the plane.
    - corner2 (list of float): The second defining corner of the plane.
    - n_1 (int): The number of points to generate along the x dimension of the plane.
    - n_2 (int): The number of points to generate along the y dimension of the plane.

    Returns:
    - points (numpy.ndarray): An array of points on the plane.
    - topology (list of list of int): A list of quadrilaterals defined by the indices of their corner points.
    """
    # Initialize the array for points
    points = np.zeros((n_1 * n_2, 3))

    # Determine fixed and varying indices
    diff = np.array(corner2) - np.array(corner1)
    fixed_index = np.argmin(np.abs(diff))
    varying_indices = [i for i in range(3) if i != fixed_index]

    # Generate grids for the varying dimensions
    grid1 = np.linspace(corner1[varying_indices[0]], corner2[varying_indices[0]], n_1)
    grid2 = np.linspace(corner1[varying_indices[1]], corner2[varying_indices[1]], n_2)

    # Create a meshgrid for the varying dimensions
    X, Y = np.meshgrid(grid1, grid2, indexing='ij')

    # Fill the points array
    points[:, varying_indices[0]] = X.ravel()
    points[:, varying_indices[1]] = Y.ravel()
    points[:, fixed_index] = corner1[fixed_index]

    # Generate topology
    topology = []
    for i in range(n_1 - 1):
        for j in range(n_2 - 1):
            # Calculate indices of the corners of each quadrilateral
            top_left = i * n_2 + j
            top_right = i * n_2 + (j + 1)
            bottom_left = (i + 1) * n_2 + j
            bottom_right = (i + 1) * n_2 + (j + 1)
            topology.append([top_left, top_right, bottom_right, bottom_left])

    return points, topology

def save_to_hdf5(filename, points, topology):
    """
    Save points and topology to an HDF5 file with a group 'static/'.

    Parameters:
    - filename (str): The name of the HDF5 file.
    - points (numpy.ndarray): Array of points to save.
    - topology (list of list of int): List of topology to save.
    """
    with h5py.File(filename, 'w') as f:
        grp = f.create_group("static")
        grp.create_dataset("points", data=points)
        grp.create_dataset("topology", data=topology)
    print(f"MicArray mesh from corners saved to {filename}")

def parse_corner(corner_str):
    """
    Parses a corner string like '[1,2,3]' into a list of floats.

    Parameters:
    - corner_str (str): The corner string to parse.

    Returns:
    - list of float: A list of floats representing the corner.
    """
    return ast.literal_eval(corner_str)

# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description='Generate a grid of points on a 2D plane in 3D space with topology.')
#     parser.add_argument('basename', type=str, help='The base name for the output files (without extension).')
#     parser.add_argument('corner1', type=str, help='The first defining corner of the plane in the format [x,y,z].')
#     parser.add_argument('corner2', type=str, help='The second defining corner of the plane in the format [x,y,z].')
#     parser.add_argument('n_1', type=int, help='The number of points along the first dimension of the plane.')
#     parser.add_argument('n_2', type=int, help='The number of points along the second dimension of the plane.')

#     args = parser.parse_args()

#     corner1 = parse_corner(args.corner1)
#     corner2 = parse_corner(args.corner2)
#     n_1 = args.n_1
#     n_2 = args.n_2
#     basename = args.basename

#     grid_points, topology = generate_plane_grid_with_topology(corner1, corner2, n_1, n_2)

#     # Save the data in npz format
#     npz_filename = basename + '.npz'
#     np.savez(npz_filename, grid_points=grid_points, topology=topology)
#     print(f"Data saved to {npz_filename}")

#     # Save the data in HDF5 format
#     hdf5_filename = basename + '.h5'
#     save_to_hdf5(hdf5_filename, grid_points, topology)
