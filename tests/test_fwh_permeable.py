"""
Checks the permeable FW-H solver against the analytic monopole and against Curle for zero velocity.
"""

import numpy as np

from helpers import load_signals, run_solver, solver_config, write_source

RADIUS = 0.5
OBSERVER = 2.0
FREQUENCY = 100.0
OMEGA = 2.0 * np.pi * FREQUENCY
RHO0 = 1.2
SOUND_SPEED = 343.0
Q0 = 1.0 / 3000.0
DT = 2.5e-5
TIMES = -0.005 + np.arange(1201) * DT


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


def monopole_on_sphere(normals):
    """
    Fields of a monopole of strength Q0 on the sphere.
    """

    phase = OMEGA * (TIMES - RADIUS / SOUND_SPEED)
    ka = OMEGA * RADIUS / SOUND_SPEED
    p = RHO0 * Q0 * OMEGA * np.cos(phase) / (4.0 * np.pi * RADIUS)
    p_dot = -RHO0 * Q0 * OMEGA**2 * np.sin(phase) / (4.0 * np.pi * RADIUS)
    u_r = Q0 * (np.sin(phase) + ka * np.cos(phase)) / (4.0 * np.pi * RADIUS**2)
    u_r_dot = Q0 * OMEGA * (np.cos(phase) - ka * np.sin(phase)) / (4.0 * np.pi * RADIUS**2)
    n = normals.shape[0]
    return {
        "p": np.repeat(p[:, None], n, axis=1),
        "p_dot": np.repeat(p_dot[:, None], n, axis=1),
        "u": u_r[:, None, None] * normals[None],
        "u_dot": u_r_dot[:, None, None] * normals[None],
    }


def fundamental(times, values):
    design = np.column_stack((np.cos(OMEGA * times), np.sin(OMEGA * times), np.ones(times.size)))
    a, b, _ = np.linalg.lstsq(design, values, rcond=None)[0]
    return complex(a, -b)


def test_sphere_gives_the_analytic_monopole(tmp_path):
    points, normals, area = sphere()
    np.testing.assert_allclose(area.sum(), 4.0 * np.pi * RADIUS**2, rtol=1.0e-12)
    source = write_source(tmp_path / "input.h5", points, normals, area, TIMES, monopole_on_sphere(normals))
    config = solver_config(source, tmp_path / "output.npz", receivers=[(OBSERVER, 0.0, 0.0)], model="fwh_permeable")
    config["acoustic_parameters"]["density"] = RHO0
    run_solver(config, tmp_path)

    time, p_acou, p_loading, p_thickness = (a.squeeze() for a in load_signals(tmp_path / "output.npz"))
    with np.load(tmp_path / "output.npz") as data:
        start, end = np.asarray(data["time_complete"], dtype=float).reshape(-1)
    np.testing.assert_allclose(
        [start, end],
        [TIMES[0] + (OBSERVER + RADIUS) / SOUND_SPEED, TIMES[-1] + (OBSERVER - RADIUS) / SOUND_SPEED],
        atol=2.0 * DT,
    )
    window = (time >= start) & (time <= end)
    t = time[window]
    exact = RHO0 * Q0 * OMEGA / (4.0 * np.pi * OBSERVER) * np.cos(OMEGA * (t - OBSERVER / SOUND_SPEED))
    assert np.max(np.abs(p_acou[window] - exact)) < 5.0e-6
    assert np.linalg.norm(p_acou[window] - exact) < 1.0e-4 * np.linalg.norm(exact)

    # Thickness and loading parts of the fundamental relative to the exact one
    n_fit = (t.size // 400) * 400
    reference = fundamental(t[:n_fit], exact[:n_fit])
    thickness = fundamental(t[:n_fit], p_thickness[window][:n_fit]) / reference
    loading = fundamental(t[:n_fit], p_loading[window][:n_fit]) / reference
    assert abs(thickness - (1.1564488584 - 0.2037270918j)) < 1.0e-3 * abs(thickness)
    assert abs(loading - (-0.1564488584 + 0.2037270918j)) < 1.0e-3 * abs(loading)


def test_zero_surface_velocity_gives_the_curle_result(tmp_path):
    rng = np.random.default_rng(7)
    points = rng.uniform(-0.2, 0.2, (6, 3))
    normals = rng.normal(size=(6, 3))
    area = rng.uniform(0.5, 1.5, 6)
    times = np.arange(300) * 1.0e-3
    phase = rng.uniform(0.0, 2.0 * np.pi, 6)
    w = 2.0 * np.pi * 40.0
    p = np.sin(w * times[:, None] + phase)
    fields = {"p": p, "p_dot": w * np.cos(w * times[:, None] + phase), "u": np.zeros((300, 6, 3))}
    fields["u_dot"] = fields["u"]
    source = write_source(tmp_path / "input.h5", points, normals, area, times, fields)
    # The wall file holds the normals out of the fluid
    wall = write_source(tmp_path / "wall.h5", points, -normals, area, times, {"p": p, "p_dot": fields["p_dot"]})

    outputs = []
    for model, path in (("curle", wall), ("fwh_permeable", source)):
        config = solver_config(path, tmp_path / f"{model}.npz", receivers=[(2.0, 0.5, -0.3), (-1.0, 1.2, 0.7)], model=model)
        config["acoustic_parameters"].update(sound_speed=25.0, density=1.7, density_scale=1.2, velocity_scale=2.0)
        run_solver(config, tmp_path, model)
        outputs.append(load_signals(tmp_path / f"{model}.npz"))
    (time_c, curle, _, _), (time_p, permeable, _, thickness) = outputs
    np.testing.assert_array_equal(time_p, time_c)
    np.testing.assert_allclose(permeable, curle, rtol=1.0e-12, atol=1.0e-14 * np.max(np.abs(curle)))
    np.testing.assert_array_equal(thickness, 0.0)
