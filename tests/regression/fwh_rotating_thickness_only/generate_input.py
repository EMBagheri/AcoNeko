from pathlib import Path
import sys

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGRESSION_ROOT))

import numpy as np
from reference_curle_fwh import (
    config_rotating_frame,
    load_yaml_config,
    write_rotating_lab_geometry_hdf5,
    write_source_hdf5,
)

N_OUTPUT_STEPS = 4801
PAD_STEPS = 80
DT = 0.0025
N_STEPS = N_OUTPUT_STEPS + 2 * PAD_STEPS

config = load_yaml_config("config.yml")
omega, axis, center, _ = config_rotating_frame(config)

points = np.array([[1.0, 0.0, 0.0]], dtype=float)
normals = np.array([[0.0, 1.0, 0.0]], dtype=float)
area = np.array([5.0], dtype=float)

tau = (np.arange(N_STEPS, dtype=float) - PAD_STEPS) * DT

p = np.zeros((N_STEPS, points.shape[0]), dtype=float)
p_dot = np.zeros_like(p)

write_source_hdf5("input.h5", points, normals, area, tau, p, p_dot)
write_rotating_lab_geometry_hdf5(
    "reference_rotated_geometry.h5",
    points,
    normals,
    area,
    tau,
    omega,
    axis,
    center,
)
print("Wrote input.h5")
print("Wrote reference_rotated_geometry.h5")
