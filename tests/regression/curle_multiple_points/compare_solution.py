from pathlib import Path
import argparse
import sys

REGRESSION_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REGRESSION_ROOT))

parser = argparse.ArgumentParser()
parser.add_argument("--no-show", action="store_true")
parser.add_argument("--save-plot", default=None)
args = parser.parse_args()

import matplotlib.pyplot as plt
import numpy as np
from reference_curle_fwh import (
    assert_close,
    CLOSURE_ATOL,
    CLOSURE_RTOL,
    REFERENCE_ATOL,
    REFERENCE_RTOL,
    ZERO_ATOL,
    config_density_scale,
    config_output_file,
    config_point_observer,
    config_sound_speed,
    config_source_file,
    config_velocity_scale,
    continuous_curle_reference,
    load_point_npz,
    load_source_hdf5,
    load_yaml_config,
    relative_l2_error,
)

config = load_yaml_config("config.yml")
source_file = config_source_file(config)
output_file = config_output_file(config)
c = config_sound_speed(config)
observer = config_point_observer(config)
density_scale = config_density_scale(config)
velocity_scale = config_velocity_scale(config)

frequencies = np.array([1.0, 1.5, 0.5])
amplitudes = np.array([1.0, 0.7, 1.2])
phases = np.array([0.0, 0.3, -0.4])
omega_p = 2.0 * np.pi * frequencies

points, normals, area, tau, p, p_dot = load_source_hdf5(source_file)
time, p_num, p_loading, p_thickness = load_point_npz(output_file)

p_reference = continuous_curle_reference(
    time,
    points,
    normals,
    area,
    observer,
    lambda s, t: amplitudes[s] * np.sin(omega_p[s] * t + phases[s]),
    lambda s, t: amplitudes[s] * omega_p[s] * np.cos(omega_p[s] * t + phases[s]),
    c,
    density_scale,
    velocity_scale,
)

assert_close("p_acou vs reference", p_num, p_reference, atol=REFERENCE_ATOL, rtol=REFERENCE_RTOL)
assert_close("p_loading vs reference", p_loading, p_reference, atol=REFERENCE_ATOL, rtol=REFERENCE_RTOL)
assert_close("p_thickness", p_thickness, np.zeros_like(p_reference), atol=ZERO_ATOL, rtol=0.0)
print(f"reference rel_l2_error={relative_l2_error(p_num, p_reference):.6e}")

fig = plt.figure()
plt.plot(time, p_num, "o:", color="blue", markersize=6, linewidth=1.2, label="aco_neko p_acou")
plt.plot(time, p_reference, "-", color="red", linewidth=1.8, label="reference")
plt.xlabel("time")
plt.ylabel("acoustic pressure")
plt.title("Curle multiple-point reference")
plt.legend()
plt.grid(True)
if args.save_plot:
    fig.savefig(args.save_plot, dpi=200, bbox_inches="tight")
if not args.no_show:
    plt.show()
plt.close(fig)
