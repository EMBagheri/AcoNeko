# AcoNeko

AcoNeko is a solver-agnostic Python package for hybrid aeroacoustic simulations developed by Eman Bagheri during the EXCELLERAT P2 project. The package has native support for the high-performance spectral element code Neko (https://github.com/ExtremeFLOW/neko) and has an adapter for OpenFOAM. It supports both post-processing and the in-situ approach using ADIOS2 for Curle's and Ffowcs Williams and Hawkings (FW-H) acoustic analogies. AcoNeko can also be used for interpolation of aeroacoustic source terms onto the acoustic mesh for a sound propagation simulation with OpenCFS.

## Installation

To install AcoNeko, use pip from the repository root:

```
pip install .                  # numpy, h5py, PyYAML, scipy, matplotlib and mpi4py (needs an MPI library)
pip install ".[adios2]"        # ADIOS2 for in situ runs and volume sources, several ranks on one stream need an MPI build
pip install ".[pysemtools]"    # pySEMTools for spectral-element volume sources, the example opencfs_volume_source needs it
# in situ, Python and the CFD code must use one ADIOS2 build, with two different versions the stream never opens
```

The first line installs all required dependencies, including h5py without MPI support. If parallel_io in the config file is enabled, HDF5 and h5py need to be built with MPI support. By default, parallel_io is disabled.

## Running a case

```
# save the configuration file below as config.yml
python examples/create_artificial_source.py   # synthetic_source.h5 in this folder, the source of the configuration below
run_aconeko config.yml                        # one process
mpirun -np 4 run_aconeko config.yml           # source points split over four ranks
run_aconeko config.yml --check-config         # only reads and checks the file
```

If the decomposition is set to receiver, the ranks share out the microphones instead. This decomposition needs a mic_array and parallel_io enabled. The HDF5 output is then written in parallel.

## The source file

```
/static/points           # (n, 3) coordinates of the n source points
/static/normals          # (n, 3) normals, only their direction counts
/static/area             # (n) area of each source point
/timestep_1              # group of the first step, attribute time, and DT for fwh_permeable
/timestep_1/p            # (n) pressure
/timestep_1/p_dot        # (n) time derivative of p
/timestep_1/u            # (n, 3) velocity, fwh_permeable only
/timestep_1/u_dot        # (n, 3) time derivative of u, fwh_permeable only
/timestep_1/rho          # (n) density, fwh_permeable, optional, always with rho_dot
/timestep_1/rho_dot      # (n) time derivative of rho
/timestep_2              # one group per step, numbered from 1
/ or /static             # attribute pressure_reference in Pa, subtracted from p, 0 if it is missing
/static                  # attribute aconeko_surface_schema, the permeable surfaces, then one output file per surface
```

The script examples/create_artificial_source.py writes a first source file for the wall of a cylinder with an oscillating pressure. Wall normals point out of the fluid, into the body, as OpenFOAM writes them. The normals of a permeable surface point out of the enclosed volume. A permeable source file needs the model fwh_permeable and a wall source file curle or fwh, otherwise the run stops.

## The configuration file

```yaml
# Setup for point microphones with Curle's analogy
# only source, acoustic_parameters, receiver and output are required,
# keys with a default can be left out
source:
  mode: hdf5_batch # or adios2_stream for an in situ run
  hdf5:
    source_file: synthetic_source.h5 # relative to the folder of the run
    start_step: 1 # default is 1
    end_step: null # default is the last timestep in the file
    stride: 1 # default is 1
    time_interpolation:
      enabled: false # true resamples uneven timesteps onto even ones
    filter:
      enabled: false # zero-phase Butterworth low-pass filter of the source
      cutoff_frequency: 400.0 # Hz for times in seconds, else 1/(time unit of the source), below half the sampling rate
      order: 5 # default is 5
  adios2: # used with adios2_stream
    io_name: curle_insitu_io # default for curle and fwh, permeable_fwh_insitu_io for fwh_permeable
    stream_name: CurleStream # default for curle and fwh, PermeableFwhStream for fwh_permeable
    data_transport: null # SST data plane, default is chosen by ADIOS2
    open_timeout_secs: 60.0 # default is 5, shorter than the start of an OpenFOAM case

source_region: # default is the whole surface
  min_corner: [-10.0, -10.0, -10.0]
  max_corner: [10.0, 10.0, 10.0]

acoustic_parameters:
  sound_speed: 343.0 # dimensional or nondimensional
  density: 1.2 # ambient density for a source without rho, default is 1
  length_scale: 1.0 # reference lengthscale, default is 1
  velocity_scale: 1.0 # reference velocity, default is 1
  density_scale: 1.0 # reference density, default is 1

acoustic_analogy:
  model: curle # or fwh, fwh_permeable

streaming:
  timestep_batch_size: 2 # source steps per batch, default is 2
  observer_batch_size: null # default is all microphones at once

parallel:
  decomposition: source # or receiver for a mic_array
  parallel_io: false # true writes with parallel HDF5, for a mic_array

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

output: # NPZ for point and directivity receivers, HDF5 for mic_array
  # a mic_array run keeps an earlier output as NAME_1.h5 and NAME_1.xdmf
  output_file: point_microphone_signal.npz # _surface_<id> added for several permeable surfaces
  write_xdmf: true # XDMF file of the HDF5 output for ParaView
  hdf5_dtype: float32 # or float64
  update:
    enabled: true # write the output while the run goes on
    flush_interval_steps: 1 # output steps between writes, default is 1
    xdmf_update_interval_steps: null # null writes the XDMF file at the end only
    reduction_block_size: 1 # default is 1

display:
  show_progress: true
  refresh_interval: 1.0 # seconds
  print_rank: 0 # rank that prints, default is 0

profiling:
  enabled: false # timing summary at the end of the run
```

```yaml
# FW-H in a rotating frame, as in examples/mic_array_fwh_rotating_cylinder,
# these two sections replace acoustic_analogy of the configuration above
acoustic_analogy:
  model: fwh

rotating_frame: # used by fwh only
  omega: 50.0 # rad/s
  rotation_axis: [0.0, 0.0, 1.0]
  rotation_center: [0.0, 0.0, 0.0]
  thickness_noise: true # adds the thickness term to the loading term
```

## Receivers and output files

```python
import numpy as np

signal = np.load("point_microphone_signal.npz")
signal["time_vector"]     # time of every sample
signal["p_acou"]          # acoustic pressure, one row per microphone
signal["time_complete"]   # time range in which each signal is complete
```

While a run goes on, the output is in the hidden file .NAME.partial.npz, or .NAME.partial.h5 and .NAME.partial.xdmf, next to the final name. It gets this name at the end unless an error or Ctrl-C removes it first.

The polar table of a directivity receiver and aconeko-spectral-report use only the samples inside the complete time range of the receivers and print how many they used.

## Tools

```
# every command answers --help and is also an operation of run_aconeko
create_xdmf synthetic_source.h5 --kind source             # XDMF file of a source file or a mic_array output
convert_to_wav point_microphone_signal.npz 500            # WAV file of the first microphone, amplitude factor 500
run_aconeko wav point_microphone_signal.npz 500           # convert_to_wav as an operation of run_aconeko
plot_spectrum                                             # spectra of NPZ, WAV and MAT signals in a GUI
plot_csv                                                  # CSV data in a GUI
concatenate_sources concatenate_sources.yml               # joins the source files of consecutive runs, see examples/concatenate_sources/run_example.sh
aconeko-spectral-report point_microphone_signal.npz --band-csv bands.csv   # narrowband and band levels, SPL
aconeko-stream-source synthetic_source.h5 &               # mock CFD that replays a source file over SST, it waits for a reader
aconeko-stream-hdf5-dump --io-name curle_insitu_io --stream-name CurleStream --steps 10   # first steps of the stream as a source file out.h5
aconeko-permeable-stream-source --surfaces examples/fwh_permeable_stream/surfaces.json &  # mock CFD for permeable FW-H
aconeko-stream-hdf5-dump --steps 10 --output permeable.h5 # first steps of the permeable stream as a source file permeable.h5
aconeko-volume-source mock_source.bp                      # small mock volume-source file
aconeko-volume-source mock_cells.bp --one-point --gradients   # finite-volume cells with gradients, by default spectral elements without gradients
```

Options of the tools have the names of the YAML keys they stand for.

## In situ runs

For an in situ run, the CFD streams the data over ADIOS2 SST. They are read by AcoNeko with source.mode adios2_stream. In the same folder, AcoNeko is started first and the CFD second. A permeable stream needs the model fwh_permeable and a wall stream curle or fwh. Any other model stops the run.

```
# examples/cylinder_aeolian_incompressible/run_coupled.sh, its streaming phase in the folder run after the warm-up
run_aconeko config.yml > aconeko.log 2>&1 &
aconeko=$!
solve > record.log 2>&1        # mpirun -np 4 pisoFoam -parallel -case case
wait "$aconeko"
```

OpenFOAM streams the data with the function objects adiosCurleWrite and adiosPermeableFwhWrite. A stream needs a fixed time between its samples. Therefore, OpenFOAM runs with adjustTimeStep set to no.

In a compressible run, both function objects subtract the ambient pressure, given as pressureReference in Pa, from the streamed pressure. The mock CFD aconeko-stream-source also subtracts the pressure_reference of the source file.

In an incompressible run, AcoNeko takes acoustic_parameters.density for the density on a permeable surface, and it must equal rhoRef of adiosPermeableFwhWrite.

## Volume sources for OpenCFS

OpenFOAM writes Lighthill sources with the function object adiosVolumeSourceWrite. The command aconeko-interpolate maps Lighthill or PCWE sources onto the acoustic mesh of OpenCFS. It keeps the integral of the source as a whole and in every acoustic cell that holds whole CFD elements. In cells smaller than the CFD elements, every CFD point counts for the cell it lies in.

```
# in examples/opencfs_volume_source, as its run_example.sh
aconeko-volume-source source.bp --steps 48   # mock source of 48 steps
aconeko-interpolate case.yml                 # one process, nodal loads acouRhsLoad in a CFS HDF5 file
cfs -p acoustics.xml acoustics               # OpenCFS reads the mesh and the loads from this file
```

```yaml
# Setup for a mock volume source on a generated box mesh
source: source.bp
output: acoustic_sources.cfs # an existing file is kept unless --overwrite
fade_in_s: 0.0 # half-Hann fade-in of the loads, default is 0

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
    grading_growth: 1.25 # growth of the cell width outside the source box, default is grading_cap

interpolation:
  quadrature_orders: [2, 4] # default is [2, 3, 4]
  correction_quality_limit: 100.0 # default is 4
  source_integral_floor: 1.0e-24 # smallest scale of the source integral checks, default is 1e-24
  h_integral_floor: 1.0e-24 # smallest scale of the lighthill_h checks, Lighthill only, default is 1e-24
  svd_relative_cutoff: 1.0e-12 # relative cutoff of the singular values, default is 1e-12
  correction_reference_floor: 1.0e-30 # smallest reference norm of the correction, default is 1e-30
  moment_floor: 1.0e-30 # smallest moment scale of the checks, default is 1e-30

resampling: # without it, every source step gives one acoustic step
  acoustic_dt_s: 0.0625
  highest_frequency_of_interest_hz: 2.0
  acoustic_mesh_band_hz: 10.0 # band of the acoustic mesh, unset by default
  producer_resolved_band_hz: 5.0 # band resolved by the CFD, unset by default
  transition_hz: 4.0
  attenuation_db: 40.0 # default is 80
  max_rational_denominator: 4096 # largest upsampling factor of the time step ratio, default is 4096
```

In the OpenCFS case, snapToCFSTimeStep="true" makes OpenCFS step n read step n of the file. The loads are given for one region only, source_support in the generated mesh. OpenCFS adds the loads of all listed regions.

## Building the OpenFOAM function objects

```
source /path/to/OpenFOAM/etc/bashrc      # tested with OpenFOAM v2606
export ADIOS2_ROOT=/path/to/adios2       # ADIOS2 built with MPI, the build of the Python bindings of AcoNeko
cd adapter/openfoam && ./Allwmake        # four libraries in FOAM_USER_LIBBIN, none in the OpenFOAM installation
```

Each function object is described in its header file in adapter/openfoam, with an example controlDict entry.

## Examples

```
# a light example runs with its run_example.sh, an example with a CFD with run_coupled.sh, the comparison with compare_aeolian.py
# run_coupled.sh needs OPENFOAM_ROOT for OpenFOAM
# FOAM_RANKS gives the ranks of the cylinder cases (4 by default), WARMUP_END and RECORD_END shorten them
# the last step of opencfs_volume_source needs the cfs command of OpenCFS on the PATH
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
openfoam_permeable_stream         icoFoam with an oscillating lid streams a sphere and a box to permeable FW-H
cylinder_aeolian_incompressible   aeolian tone of a cylinder, pisoFoam and Curle
cylinder_aeolian_compressible     aeolian tone of a cylinder, rhoPimpleFoam and permeable FW-H
cylinder_aeolian_comparison       peak frequency and level of the two cylinder tones
opencfs_volume_source             mock volume source, aconeko-interpolate and OpenCFS
```

## Tests

```
pip install ".[dev]"
python -m pytest tests -rs     # -rs gives the reason of each skip
# a test is skipped only when ADIOS2, an ADIOS2 with MPI, h5py with MPI or pySEMTools is missing
```

## License

AcoNeko is distributed under the MIT License, given in LICENSE. The OpenFOAM function objects in adapter/openfoam link against OpenFOAM and are distributed under the GNU General Public License, version 3 or any later version.
