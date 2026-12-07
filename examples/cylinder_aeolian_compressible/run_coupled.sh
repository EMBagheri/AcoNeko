#!/usr/bin/env bash
# Aeolian tone of a cylinder of D = 0.1 m at U = 17.15 m/s with permeable FW-H
cd "$(dirname "$0")"
# OpenFOAM with the function objects of adapter/openfoam/Allwmake and ADIOS2 on LD_LIBRARY_PATH
FOAM_CONFIG_MODE=o . "${OPENFOAM_ROOT:?set OPENFOAM_ROOT to the OpenFOAM installation}/etc/bashrc"
set -eo pipefail # keep after the OpenFOAM bashrc
ranks="${FOAM_RANKS:-4}"

# Copies the controlDict of a phase, shortened to an end time if one is given
phase() {
  cp case/system/controlDict.$1 case/system/controlDict
  [[ -n "${2:-}" ]] || return 0
  dt=$(foamDictionary case/system/controlDict -entry deltaT -value)
  foamDictionary case/system/controlDict -entry endTime -set "$2"
  foamDictionary case/system/controlDict -entry writeInterval -set "$(awk -v e="$2" -v d="$dt" 'BEGIN {printf "%d", e / d + 0.5}')"
}
# rhoPimpleFoam on FOAM_RANKS ranks, default is 4
solve() {
  if ((ranks > 1)); then mpirun -np "$ranks" rhoPimpleFoam -parallel -case case; else rhoPimpleFoam -case case; fi
}

# Mesh and initial field in a new run folder
rm -rf run && mkdir run && cp -r case config.yml run/ && cd run
phase warmup "${WARMUP_END:-}"
blockMesh -case case > blockMesh.log
setFields -case case > setFields.log
# Decomposition for more than one rank
if ((ranks > 1)); then
  foamDictionary case/system/decomposeParDict -entry numberOfSubdomains -set "$ranks"
  foamDictionary case/system/decomposeParDict -entry simpleCoeffs.n -set "($ranks 1 1)"
  decomposePar -case case > decomposePar.log
fi
# Warm-up without streaming
solve > warmup.log 2>&1
# Streaming phase, aconeko reads the stream through the SST contact file in this folder
phase record "${RECORD_END:-}"
run_aconeko config.yml > aconeko.log 2>&1 &
aconeko=$!
solve > record.log 2>&1
wait "$aconeko"
echo "microphone signal: $(pwd)/cylinder_aeolian_permeable.npz"
