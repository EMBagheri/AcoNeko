#!/usr/bin/env bash
# Permeable FW-H on a sphere and a box streamed by icoFoam, see case/system/controlDict
cd "$(dirname "$0")"
# OpenFOAM with the function objects of adapter/openfoam/Allwmake and ADIOS2 on LD_LIBRARY_PATH
FOAM_CONFIG_MODE=o . "${OPENFOAM_ROOT:?set OPENFOAM_ROOT to the OpenFOAM installation}/etc/bashrc"
set -eo pipefail # keep after the OpenFOAM bashrc

# Mesh in a new run folder
rm -rf run && mkdir run && cp -r case config.yml run/ && cd run
blockMesh -case case > blockMesh.log
# aconeko in the background, both programs in this folder for the SST contact file
run_aconeko config.yml > aconeko.log 2>&1 &
aconeko=$!
icoFoam -case case > icoFoam.log 2>&1
wait "$aconeko"
echo "surface signals and logs are in $(pwd)"
