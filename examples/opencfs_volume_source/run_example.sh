#!/bin/sh
# Runs the openCFS example on a mock Lighthill volume source
set -e
cd "$(dirname "$0")"
# Remove the outputs of an earlier run
rm -rf source.bp acoustic_sources.cfs results_hdf5 acoustics.info.xml
# Mock source of 48 steps
aconeko-volume-source source.bp --steps 48
# Acoustic mesh and nodal loads for openCFS
aconeko-interpolate case.yml
# Transient openCFS run
cfs -p acoustics.xml acoustics
