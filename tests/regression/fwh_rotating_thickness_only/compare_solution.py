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
    config_rotating_frame,
    config_sound_speed,
    config_source_file,
    config_velocity_scale,
    lab_frame_fwh_reference_global_search,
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
omega, axis, center, thickness_noise = config_rotating_frame(config)

points, normals, area, tau, p, p_dot = load_source_hdf5(source_file)
time, p_num, p_loading_num, p_thickness_num = load_point_npz(output_file)

assert_close("p_acou = p_loading + p_thickness", p_num, p_loading_num + p_thickness_num, atol=CLOSURE_ATOL, rtol=CLOSURE_RTOL)

p_reference, p_loading_reference, p_thickness_reference = lab_frame_fwh_reference_global_search(
    time,
    "reference_rotated_geometry.h5",
    p,
    p_dot,
    observer,
    c,
    thickness_noise,
    density_scale,
    velocity_scale,
)

assert_close("p_acou vs reference", p_num, p_reference, atol=REFERENCE_ATOL, rtol=REFERENCE_RTOL)
assert_close("p_loading vs reference", p_loading_num, p_loading_reference, atol=REFERENCE_ATOL, rtol=REFERENCE_RTOL)
assert_close("p_thickness vs reference", p_thickness_num, p_thickness_reference, atol=REFERENCE_ATOL, rtol=REFERENCE_RTOL)
assert_close("p_loading should be zero", p_loading_num, np.zeros_like(p_loading_num), atol=ZERO_ATOL, rtol=0.0)
if np.max(np.abs(p_thickness_num)) <= 1.0e-8:
    raise AssertionError("Thickness signal is unexpectedly small.")
print(f"reference rel_l2_error={relative_l2_error(p_num, p_reference):.6e}")

fig = plt.figure()
plt.plot(time, p_num, "o:", color="blue", markersize=6, linewidth=1.2, label="aco_neko p_acou")
plt.plot(time, p_reference, "-", color="red", linewidth=1.8, label="reference")
plt.xlabel("time")
plt.ylabel("acoustic pressure")
plt.title("FWH rotating thickness-only reference")
plt.legend()
plt.grid(True)
if args.save_plot:
    fig.savefig(args.save_plot, dpi=200, bbox_inches="tight")
if not args.no_show:
    plt.show()
plt.close(fig)
