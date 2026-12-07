# aconeko

aconeko is a Python package for aeroacoustic simulations with Neko and OpenFOAM. It computes the acoustic pressure at microphones from the surface data of a CFD run, offline from HDF5 source files or in situ over ADIOS2 while the CFD runs. Curle's analogy is used for stationary walls and the Ffowcs Williams and Hawkings (FW-H) equation for rotating and permeable surfaces. Volume sources of the CFD can also be interpolated onto an acoustic mesh of OpenCFS.

## Installation

To install aconeko, use pip from the repository root:

```
pip install .                  # numpy, h5py, PyYAML, scipy, matplotlib and mpi4py (needs an MPI library)
pip install ".[adios2]"        # ADIOS2 for in situ runs and volume sources, several ranks on one stream need an MPI build
pip install ".[pysemtools]"    # pySEMTools for spectral-element volume sources from Neko
```

The first line installs all required dependencies, including h5py without MPI support. If parallel_io in the config file is enabled, HDF5 and h5py need to be built with MPI support. By default, parallel_io is disabled.

## Running a case

```
run_aconeko config.yml                  # one process
mpirun -np 4 run_aconeko config.yml     # source points split over four ranks
run_aconeko config.yml --check-config   # only reads and checks the file
```

If the decomposition is set to receiver, the ranks share out the microphones instead. The HDF5 output is then written in parallel.

## The configuration file

```yaml
# Setup for point microphones with Curle's analogy
# only source, acoustic_parameters, receiver and output are required,
# keys that are left out take their defaults
simulation:
  run_mode: offline # or online for a stream

source:
  mode: hdf5_batch # or adios2_stream
  hdf5:
    source_file: synthetic_source.h5 # relative to the folder of the run
    start_step: 1 # default is 1
    end_step: null # default is the last timestep in the file
    stride: 1 # default is 1
    time_interpolation:
      enabled: false # true resamples uneven timesteps onto even ones
    filter:
      enabled: false # zero-phase Butterworth low-pass filter of the source
      cutoff_frequency: 1200.0
      order: 5 # default is 5
  adios2: # used with adios2_stream
    io_name: curle_insitu_io
    stream_name: CurleStream
    data_transport: null # SST data plane, default is chosen by ADIOS2
    open_timeout_secs: 60.0 # default is 5

source_region: # default is the whole surface
  min_corner: [-10.0, -10.0, -10.0]
  max_corner: [10.0, 10.0, 10.0]

acoustic_parameters:
  sound_speed: 343.0 # dimensional or nondimensional
  density: 1.2 # ambient density, default is 1
  length_scale: 1.0 # reference lengthscale, default is 1
  velocity_scale: 1.0 # reference velocity, default is 1
  density_scale: 1.0 # reference density, default is 1

acoustic_analogy:
  model: curle # or fwh, fwh_permeable

rotating_frame: # enabled for fwh only
  enabled: false
  omega: 0.0 # rad/s
  rotation_axis: [0.0, 0.0, 1.0]
  rotation_center: [0.0, 0.0, 0.0]
  thickness_noise: false # adds the thickness term to the loading term

streaming:
  timestep_batch_size: 2 # source steps per batch, default is 2
  observer_batch_size: null # default is all microphones at once

parallel:
  decomposition: source # or receiver
  parallel_io: false # true writes with parallel HDF5

receiver:
  type: point # or mic_array, directivity
  method: from_corners # for mic_array, or from_existing_mesh
  point:
    receiver_coords:
      - [3.0, 2.0, 30.0]
      - [31.0, 21.0, 3.0]
  from_corners:
    corner_1: [-100.0, -100.0, 1.0]
    corner_2: [100.0, 100.0, 1.0]
    n_1: 20 # microphones in the first direction
    n_2: 20 # microphones in the second direction
  from_existing_mesh:
    existing_mesh: existingMesh.h5 # /static/points and /static/topology, relative to this file
  directivity:
    kind: arc # or circle, hemisphere
    center_m: [0.0, 0.0, 0.0]
    radius_m: 30.0
    plane_normal: [0.0, 0.0, 1.0] # polar_axis for a hemisphere
    reference_direction: [1.0, 0.0, 0.0] # 0 deg
    angular_span_deg: [0.0, 180.0] # arc only
    samples: [37] # [n_polar, n_azimuth] for a hemisphere
    bands: third_octave # or octave, band levels per angle in a _polar.csv file
    reference_pressure_pa: 2.0e-5 # default is 20 micropascal

output:
  format: npz # npz for point and directivity, hdf5 for mic_array
  output_file: point_microphone_signal.npz # _surface_<id> added for several permeable surfaces
  write_xdmf: true # XDMF file of the HDF5 output for ParaView
  hdf5_dtype: float32 # or float64
  update:
    enabled: true # write the output while the run goes on
    flush_interval_steps: 1 # output steps between writes, default is 1
    xdmf_update_interval_steps: null # null writes the XDMF file at the end only
    reduction_block_size: 1 # default is 1
    atomic_npz: true # default is true

display:
  show_progress: true
  refresh_interval: 1.0 # seconds
  print_rank: 0 # rank that prints, default is 0

profiling:
  enabled: false # timing summary at the end of the run
```

## Receivers and output files

```python
import numpy as np

signal = np.load("point_microphone_signal.npz")
signal["time_vector"]     # time of every sample
signal["p_acou"]          # acoustic pressure, one row per microphone
signal["time_complete"]   # time range in which the signal is complete
```

## Tools

```
# every command answers --help
create_xdmf synthetic_source.h5 --kind source        # XDMF file of a source file or a mic_array output
convert_to_wav signal.npz 500                        # WAV file of the first microphone, amplitude factor 500
run_aconeko wav signal.npz 500                       # convert_to_wav as an operation of run_aconeko
plot_spectrum                                        # spectra of NPZ, WAV and MAT signals in a GUI
plot_csv                                             # CSV data in a GUI
concatenate_sources concatenate_sources.yml          # joins the source files of consecutive runs
aconeko-spectral-report signal.npz --band-csv bands.csv   # narrowband and band levels, SPL
aconeko-stream-hdf5-dump --steps 10                  # first steps of a stream as a source file
aconeko-stream-source synthetic_source.h5            # mock CFD that replays a source file over SST
aconeko-permeable-stream-source --surfaces surfaces.json  # mock CFD for permeable FW-H
aconeko-volume-source source.bp                      # small mock volume-source file
```

## In situ runs

For an in situ run, the CFD streams the data over ADIOS2 SST. They are read by aconeko in the online run mode. In the same folder, aconeko is started first and the CFD second.

```
# examples/cylinder_aeolian_incompressible/run_coupled.sh
run_aconeko config.yml > aconeko.log 2>&1 &
mpirun -np 4 pisoFoam -parallel -case case > record.log 2>&1
wait
```

OpenFOAM streams the data with the function objects adiosCurleWrite and adiosPermeableFwhWrite. A stream needs a fixed time between its samples. Therefore, OpenFOAM runs with adjustTimeStep set to no.

## Volume sources for OpenCFS

OpenFOAM writes Lighthill sources with the function object adiosVolumeSourceWrite. The command aconeko-interpolate maps Lighthill or PCWE sources onto the acoustic mesh of OpenCFS. It keeps the integral of the source in every cell.

```
aconeko-volume-source source.bp --steps 48   # mock source of the example opencfs_volume_source
aconeko-interpolate case.yml                 # one process, nodal loads acouRhsLoad in a CFS HDF5 file
cfs -p acoustics.xml acoustics               # OpenCFS reads the mesh and the loads from this file
```

```yaml
# Setup for a mock volume source on a generated box mesh
source: source.bp
output: acoustic_sources.cfs # an existing file is kept unless --overwrite

acoustic_mesh: # file for a CFS HDF5 mesh, or structured for a generated one
  structured:
    source_min_m: [-5.0, -1.0, -1.0] # box that holds the whole source
    source_max_m: [5.0, 1.0, 1.0]
    margins_m: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] # x_min, x_max, y_min, y_max, z_min, z_max
    pml_thickness_m: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    core_spacing_m: [1.0, 1.0, 1.0] # cell size in the source box
    highest_frequency_hz: 10.0
    minimum_sound_speed_m_s: 343.0
    points_per_wavelength: 10.0
    grading_cap: 1.25 # largest ratio of neighboring cell widths

interpolation:
  quadrature_orders: [2, 4] # default is [2, 3, 4]
  correction_quality_limit: 100.0 # default is 4

resampling: # without it, every source step gives one acoustic step
  acoustic_dt_s: 0.0625
  highest_frequency_of_interest_hz: 2.0
  transition_hz: 4.0
  attenuation_db: 40.0 # default is 80
```

In the OpenCFS case, snapToCFSTimeStep="true" makes OpenCFS step n read step n of the file. The loads are given for one region only, source_support in the generated mesh. OpenCFS adds the loads of all listed regions.

## Building the OpenFOAM function objects

```
source /path/to/OpenFOAM/etc/bashrc      # tested with OpenFOAM v2606
export ADIOS2_ROOT=/path/to/adios2       # ADIOS2 built with MPI
cd adapter/openfoam && ./Allwmake        # four libraries in FOAM_USER_LIBBIN, none in the OpenFOAM installation
```

## Examples

```
# a light example runs with its run_example.sh, an example with a CFD with run_coupled.sh
# run_coupled.sh needs OPENFOAM_ROOT for OpenFOAM
# FOAM_RANKS gives the ranks of the cylinder cases (4 by default), WARMUP_END and RECORD_END shorten them
point_microphone                  Curle at two point microphones, WAV file of the first one
mic_array_from_corners            Curle on a plane of 20 x 20 microphones from two corners
mic_array_from_mesh               Curle on microphones read from a mesh file
mic_array_fwh_rotating_cylinder   FW-H in a rotating frame, a cylinder spinning at 50 rad/s
concatenate_sources               two overlapping source files joined, then Curle
directivity_presets               37 microphones on an arc and a third-octave polar table
permeable_fwh_monopole            permeable FW-H on a sphere around a monopole
adios2_streaming                  Curle in situ with the mock source aconeko-stream-source
fwh_permeable_stream              permeable FW-H in situ on a sphere and a box
openfoam_insitu                   case file and controlDict block for Curle with OpenFOAM
openfoam_permeable_stream         icoFoam streams a sphere and a box to permeable FW-H
cylinder_aeolian_incompressible   aeolian tone of a cylinder, pisoFoam and Curle
cylinder_aeolian_compressible     aeolian tone of a cylinder, rhoPimpleFoam and permeable FW-H
cylinder_aeolian_comparison       peak frequency and level of the two cylinder tones
opencfs_volume_source             mock volume source, aconeko-interpolate and OpenCFS
```

## Tests

```
pip install ".[dev]"
python -m pytest tests -rs     # -rs gives the reason of each skip
# a test is skipped only when the ADIOS2 bindings, h5py with MPI or pySEMTools are missing
```

## License

aconeko is distributed under the MIT License, given in LICENSE. The OpenFOAM function objects in adapter/openfoam link against OpenFOAM and are distributed under the GNU General Public License version 3.
