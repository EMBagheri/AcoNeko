#!/usr/bin/env python3
"""
Writes a synthetic source file of a cylinder with an oscillating wall pressure.
"""

import argparse

import h5py
import numpy as np

RADIUS = 1.0
LENGTH = 4.0


def cylinder(n_theta, n_z):
    """
    Returns points, normals and areas on the cylinder wall, the normals point into the cylinder.
    """

    theta, z = np.meshgrid(
        np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False),
        np.linspace(-0.5 * LENGTH, 0.5 * LENGTH, n_z),
    )
    theta, z = theta.ravel(), z.ravel()
    normals = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
    points = RADIUS * normals + np.column_stack([np.zeros_like(z), np.zeros_like(z), z])
    area = np.full(theta.size, RADIUS * 2.0 * np.pi / n_theta * LENGTH / n_z)
    return points, normals, area, theta, z


def main():
    parser = argparse.ArgumentParser(description="Write a synthetic source file for a cylinder with an oscillating wall pressure.")
    parser.add_argument("--output", default="synthetic_source.h5")
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--n-theta", type=int, default=64)
    parser.add_argument("--n-z", type=int, default=16)
    parser.add_argument("--frequency", type=float, default=3.0, help="lift frequency in Hz")
    args = parser.parse_args()

    points, normals, area, theta, z = cylinder(args.n_theta, args.n_z)
    omega = 2.0 * np.pi * args.frequency
    # Small phase drift along the span
    drift = 0.3 * np.sin(np.pi * z / LENGTH)

    with h5py.File(args.output, "w") as h5:
        h5.create_dataset("static/points", data=points)
        h5.create_dataset("static/normals", data=normals)
        h5.create_dataset("static/area", data=area)
        for step in range(1, args.n_steps + 1):
            t = args.start_time + (step - 1) * args.dt
            # Lift-like part and a weaker drag-like part at twice the frequency
            p = np.sin(theta) * np.sin(omega * t + drift) + 0.2 * np.cos(theta) * np.sin(2.0 * omega * t)
            # Exact time derivative of p
            p_dot = omega * (np.sin(theta) * np.cos(omega * t + drift) + 0.4 * np.cos(theta) * np.cos(2.0 * omega * t))
            group = h5.create_group(f"timestep_{step}")
            group.attrs["time"] = t
            group.attrs["DT"] = args.dt
            group.create_dataset("p", data=p)
            group.create_dataset("p_dot", data=p_dot)

    print(f"wrote {args.output}: {points.shape[0]} points, {args.n_steps} steps of {args.dt} s")


if __name__ == "__main__":
    main()
