#!/usr/bin/env python3
"""
Writes the exact field of a monopole on a sphere of radius 0.5 m around it.
"""

import h5py
import numpy as np

RADIUS = 0.5
FREQUENCY = 100.0
RHO0 = 1.2
SOUND_SPEED = 343.0
Q0 = 1.0 / 3000.0
DT = 2.5e-5
TIMES = -0.005 + np.arange(1601) * DT


def sphere(n_mu=24, n_phi=48):
    """
    Returns points, normals and areas of the sphere, Gauss-Legendre in cos(theta) and uniform in phi.
    """

    mu, weights = np.polynomial.legendre.leggauss(n_mu)
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    sin_theta = np.sqrt(1.0 - mu**2)
    normals = np.stack(np.broadcast_arrays(
        sin_theta[:, None] * np.cos(phi), sin_theta[:, None] * np.sin(phi), mu[:, None],
    ), axis=-1).reshape(-1, 3)
    area = np.repeat(RADIUS**2 * weights * 2.0 * np.pi / n_phi, n_phi)
    return RADIUS * normals, normals, area


def main():
    points, normals, area = sphere()
    omega = 2.0 * np.pi * FREQUENCY
    ka = omega * RADIUS / SOUND_SPEED
    with h5py.File("permeable_monopole_source.h5", "w") as h5:
        h5.create_dataset("static/points", data=points)
        h5.create_dataset("static/normals", data=normals)
        h5.create_dataset("static/area", data=area)
        for step, t in enumerate(TIMES, start=1):
            # Pressure and radial velocity of the monopole at the sphere radius
            phase = omega * (t - RADIUS / SOUND_SPEED)
            p = RHO0 * Q0 * omega * np.cos(phase) / (4.0 * np.pi * RADIUS)
            p_dot = -RHO0 * Q0 * omega**2 * np.sin(phase) / (4.0 * np.pi * RADIUS)
            u_r = Q0 * (np.sin(phase) + ka * np.cos(phase)) / (4.0 * np.pi * RADIUS**2)
            u_r_dot = Q0 * omega * (np.cos(phase) - ka * np.sin(phase)) / (4.0 * np.pi * RADIUS**2)
            group = h5.create_group(f"timestep_{step}")
            group.attrs["time"] = t
            group.attrs["DT"] = DT
            group.create_dataset("p", data=np.full(len(points), p))
            group.create_dataset("p_dot", data=np.full(len(points), p_dot))
            group.create_dataset("u", data=u_r * normals)
            group.create_dataset("u_dot", data=u_r_dot * normals)

    # Analytic amplitude at the microphone 2 m away
    amplitude = RHO0 * Q0 * omega / (4.0 * np.pi * 2.0)
    print(f"wrote permeable_monopole_source.h5: {len(points)} points, {TIMES.size} steps")
    print(f"expected amplitude at the microphone 2 m away: {amplitude:.4f} Pa")


if __name__ == "__main__":
    main()
