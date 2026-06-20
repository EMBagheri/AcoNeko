#!/usr/bin/env bash
# Runs the microphone array example on a mesh file
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$(cd ../.. && pwd)/src:${PYTHONPATH:-}"
python ../create_artificial_source.py --output synthetic_source.h5 --xdmf synthetic_source.xdmf --n-steps 1000 --dt 0.001 --n-theta 96 --n-z 48
python - <<'PYCODE'
from aco_neko.mesh import generate_plane_grid_with_topology, save_receiver_mesh_hdf5
points, topology = generate_plane_grid_with_topology([-200.0, -200.0, 1.0], [200.0, 200.0, 1.0], 40, 40)
save_receiver_mesh_hdf5('existingMesh.h5', points, topology)
PYCODE
python -m aco_neko.run_aco_neko mic_array_from_mesh.yml
