from pathlib import Path
import sys

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGRESSION_ROOT))

import numpy as np
from reference_curle_fwh import write_source_hdf5

N_STEPS = 1001
DT = 0.002
P0 = 1.0
OMEGA_P = 2.0 * np.pi * 2.0

tau = np.arange(N_STEPS, dtype=float) * DT
points = np.array([[0.0, 0.0, 0.0]])
normals = np.array([[1.0, 0.0, 0.0]])
area = np.array([1.0])
p = (P0 * np.sin(OMEGA_P * tau))[:, None]
p_dot = (P0 * OMEGA_P * np.cos(OMEGA_P * tau))[:, None]
write_source_hdf5("input.h5", points, normals, area, tau, p, p_dot)
print("Wrote input.h5")
