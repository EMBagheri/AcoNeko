# aconeko

aconeko is a Python package for aeroacoustic simulations with Neko. It computes the acoustic pressure at microphones from the surface data of a CFD run. The data are read offline from HDF5 source files or in situ over ADIOS2 SST while Neko runs. Curle's analogy is used for stationary walls. The Ffowcs Williams and Hawkings (FW-H) equation is used for surfaces in a rotating frame.

## Installation

To install aconeko, use pip from the repository root:

```
pip install -e .
```

This installs numpy, h5py, PyYAML, scipy and mpi4py. In situ runs need the Python bindings of ADIOS2:

```
pip install -e ".[adios2]"
```

The plotting tools also need matplotlib. If parallel_io in the config file is enabled, HDF5 and h5py need to be built with MPI support. By default, parallel_io is disabled.

## Running a case

```
run_aconeko config.yml                  # one process
mpirun -np 4 run_aconeko config.yml     # source points split over four ranks
```

If the decomposition is set to receiver, the ranks share out the microphones instead and write the HDF5 output in parallel.

Microphones are points, a plane given by two corners or the points of a mesh. Point microphones end up in an NPZ file. Arrays go into an HDF5 file that ParaView opens through its XDMF file. In both, time_complete marks the time range in which the signal is complete.

## Tools

```
create_xdmf synthetic_source.h5 --kind source     # XDMF file of a source file or a mic_array output
convert_to_wav point_microphone_signal.npz 500    # WAV file of the first microphone, amplitude factor 500
concatenate_sources concatenate_sources.yml       # joins the source files of consecutive runs
plot_spectrum                                     # spectra in a GUI
plot_csv                                          # CSV data in a GUI
```

## Tests

```
python -m pytest                 # unit tests, the regression cases are skipped
python -m pytest --run-regression    # five regression cases, two for Curle and three for FW-H
```

## License

aconeko is distributed under the MIT License. Its text is in the file LICENSE.
