from pathlib import Path
import sys

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGRESSION_ROOT))

import numpy as np
from reference_curle_fwh import write_source_hdf5

N_STEPS = 501
DT = 0.004

tau = np.arange(N_STEPS, dtype=float) * DT
points = np.array([
    [0.0, 0.0, 0.0],
    [0.5, 0.2, 0.0],
    [-0.25, 0.4, 0.1],
])
normals = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
])
area = np.array([1.0, 0.5, 0.75])
frequencies = np.array([1.0, 1.5, 0.5])
amplitudes = np.array([1.0, 0.7, 1.2])
phases = np.array([0.0, 0.3, -0.4])
p = np.zeros((N_STEPS, 3))
p_dot = np.zeros_like(p)
for s in range(3):
    omega_p = 2.0 * np.pi * frequencies[s]
    p[:, s] = amplitudes[s] * np.sin(omega_p * tau + phases[s])
    p_dot[:, s] = amplitudes[s] * omega_p * np.cos(omega_p * tau + phases[s])
write_source_hdf5("input.h5", points, normals, area, tau, p, p_dot)
print("Wrote input.h5")
