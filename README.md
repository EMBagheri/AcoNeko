# acoNeko

acoNeko is a Python package for aeroacoustics simulations with Neko. The package includes tools for pre and post-processing of the source domain and the signal.

## Installation

To install acoNeko, use pip:

``` pip install acoNeko ```

This installs all required dependencies, including h5py without MPI support. If `parallel-IO` in the config file is enabled, HDF5 needs to be built with MPI support. By default, `parallel-IO` is disabled.

## Running the Simulation

``` run_acoNeko config.yml ```




