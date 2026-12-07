#!/usr/bin/env bash
# Runs the microphone array example on a mesh file
set -euo pipefail
cd "$(dirname "$0")"

# Synthetic cylinder source with a 20 Hz lift
python3 ../create_artificial_source.py --n-steps 1200 --dt 0.001 --frequency 20
# Mesh of 20 x 20 points with its topology in existingMesh.h5
python3 - <<'PY'
import h5py
from aconeko.mesh import generate_plane_grid_with_topology

points, topology = generate_plane_grid_with_topology([-200.0, -200.0, 1.0], [200.0, 200.0, 1.0], 20, 20)
with h5py.File("existingMesh.h5", "w") as h5:
    h5.create_dataset("static/points", data=points)
    h5.create_dataset("static/topology", data=topology)
PY
# Microphones on the mesh
run_aconeko mic_array_from_mesh.yml
