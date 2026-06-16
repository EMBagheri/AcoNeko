#!/usr/bin/env bash
# Runs the microphone array example on a mesh file
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)/src:${PYTHONPATH:-}"
python ../create_artificial_source.py --output cyl_boundary_layer.h5 --xdmf cyl_boundary_layer.xdmf --n-steps 1000 --dt 0.001 --n-theta 96 --n-z 48
python - <<'PYCODE'
from aco_neko.mesh import generate_plane_grid_with_topology, save_receiver_mesh_hdf5
points, topology = generate_plane_grid_with_topology([-400.0, -400.0, 1.0], [400.0, 400.0, 1.0], 60, 60)
save_receiver_mesh_hdf5('existingMesh.h5', points, topology)
PYCODE
python -m aco_neko.run_aco_neko mic_array_from_mesh.yml
