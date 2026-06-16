#!/usr/bin/env python3
"""
Writes a synthetic source file of a cylinder with an oscillating wall pressure.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def build_cylinder_surface(
    radius: float,
    length: float,
    n_theta: int,
    n_z: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    z = np.linspace(-0.5 * length, 0.5 * length, n_z)

    theta_grid, z_grid = np.meshgrid(theta, z, indexing="xy")

    x_grid = radius * np.cos(theta_grid)
    y_grid = radius * np.sin(theta_grid)

    points = np.column_stack(
        [
            x_grid.ravel(),
            y_grid.ravel(),
            z_grid.ravel(),
        ]
    )

    normals = np.column_stack(
        [
            np.cos(theta_grid).ravel(),
            np.sin(theta_grid).ravel(),
            np.zeros(theta_grid.size),
        ]
    )

    dtheta = 2.0 * np.pi / n_theta
    dz = length / (n_z - 1)
    area = np.full(points.shape[0], radius * dtheta * dz)

    quads = []
    for iz in range(n_z - 1):
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            p0 = iz * n_theta + it
            p1 = iz * n_theta + it_next
            p2 = (iz + 1) * n_theta + it_next
            p3 = (iz + 1) * n_theta + it
            quads.append([p0, p1, p2, p3])
    topology = np.asarray(quads, dtype=np.int64)

    return points, normals, area, topology, theta_grid.ravel(), z_grid.ravel()


def periodic_gaussian(theta: np.ndarray, center: float, width: float) -> np.ndarray:
    delta = np.angle(np.exp(1j * (theta - center)))
    return np.exp(-0.5 * (delta / width) ** 2)


def pressure_and_derivative(
    theta: np.ndarray,
    z: np.ndarray,
    time: float,
    length: float,
    pressure_amplitude: float,
    shedding_frequency: float,
    second_harmonic_strength: float,
    spanwise_phase_strength: float,
    lobe_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    omega = 2.0 * np.pi * shedding_frequency

    upper_lobe = periodic_gaussian(theta, 0.5 * np.pi, lobe_width)
    lower_lobe = periodic_gaussian(theta, 1.5 * np.pi, lobe_width)
    wake_lobe = periodic_gaussian(theta, np.pi, 0.85 * lobe_width)
    front_lobe = periodic_gaussian(theta, 0.0, 1.15 * lobe_width)

    lift_shape = upper_lobe - lower_lobe
    drag_shape = wake_lobe - 0.55 * front_lobe

    envelope = 0.55 + 0.45 * np.exp(-(z / (0.42 * length)) ** 2)
    spanwise_phase = spanwise_phase_strength * np.sin(2.0 * np.pi * z / length)
    spanwise_modulation = 1.0 + 0.08 * np.cos(2.0 * np.pi * z / length)

    lift_phase = omega * time + spanwise_phase
    drag_phase = 2.0 * omega * time + 0.35 + 0.5 * spanwise_phase
    side_phase = omega * time - 0.55 + spanwise_phase

    lift = lift_shape * np.sin(lift_phase)
    drag = second_harmonic_strength * drag_shape * np.sin(drag_phase)
    side_bias = 0.10 * np.sin(theta - 0.25) * np.cos(side_phase)

    p = pressure_amplitude * envelope * spanwise_modulation * (lift + drag + side_bias)

    lift_dot = lift_shape * omega * np.cos(lift_phase)
    drag_dot = second_harmonic_strength * drag_shape * (2.0 * omega) * np.cos(drag_phase)
    side_bias_dot = -0.10 * np.sin(theta - 0.25) * omega * np.sin(side_phase)

    p_dot = pressure_amplitude * envelope * spanwise_modulation * (
        lift_dot + drag_dot + side_bias_dot
    )

    return p, p_dot


def write_source_xdmf(
    xdmf_file: Path,
    hdf5_file: Path,
    n_points: int,
    n_quads: int,
    n_steps: int,
    dt: float,
    start_time: float = 0.0,
) -> None:
    h5_name = hdf5_file.name

    grids = []
    for step in range(1, n_steps + 1):
        time_value = start_time + (step - 1) * dt
        grids.append(
            f"""      <Grid Name="timestep_{step}" GridType="Uniform">
        <Time Value="{time_value:.16e}"/>
        <Topology TopologyType="Quadrilateral" NumberOfElements="{n_quads}">
          <DataItem Format="HDF" Dimensions="{n_quads} 4" NumberType="Int">
            {h5_name}:/static/topology
          </DataItem>
        </Topology>
        <Geometry GeometryType="XYZ">
          <DataItem Format="HDF" Dimensions="{n_points} 3" NumberType="Float" Precision="8">
            {h5_name}:/static/points
          </DataItem>
        </Geometry>
        <Attribute Name="p" AttributeType="Scalar" Center="Node">
          <DataItem Format="HDF" Dimensions="{n_points}" NumberType="Float" Precision="8">
            {h5_name}:/timestep_{step}/p
          </DataItem>
        </Attribute>
        <Attribute Name="p_dot" AttributeType="Scalar" Center="Node">
          <DataItem Format="HDF" Dimensions="{n_points}" NumberType="Float" Precision="8">
            {h5_name}:/timestep_{step}/p_dot
          </DataItem>
        </Attribute>
      </Grid>"""
        )

    xdmf = f"""<?xml version="1.0" ?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="cylinder_pressure_time_series" GridType="Collection" CollectionType="Temporal">
{chr(10).join(grids)}
    </Grid>
  </Domain>
</Xdmf>
"""
    xdmf_file.write_text(xdmf)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="cyl_boundary_layer.h5")
    parser.add_argument("--xdmf", default="cyl_boundary_layer.xdmf")
    parser.add_argument("--n-steps", type=int, default=1000)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--start-time", type=float, default=0.0)
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--length", type=float, default=4.0)
    parser.add_argument("--n-theta", type=int, default=128)
    parser.add_argument("--n-z", type=int, default=64)
    parser.add_argument("--pressure-amplitude", type=float, default=1.0)
    parser.add_argument("--shedding-frequency", type=float, default=3.0)
    parser.add_argument("--second-harmonic-strength", type=float, default=0.22)
    parser.add_argument("--spanwise-phase-strength", type=float, default=0.12)
    parser.add_argument("--lobe-width", type=float, default=0.55)
    parser.add_argument("--compression", default="gzip", choices=["none", "gzip", "lzf"])
    parser.add_argument("--no-xdmf", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    xdmf_file = Path(args.xdmf)

    if args.n_theta < 3:
        raise ValueError("--n-theta must be at least 3")
    if args.n_z < 2:
        raise ValueError("--n-z must be at least 2")
    if args.n_steps < 2:
        raise ValueError("--n-steps must be at least 2")
    if args.shedding_frequency <= 0.0:
        raise ValueError("--shedding-frequency must be positive")
    if args.lobe_width <= 0.0:
        raise ValueError("--lobe-width must be positive")

    compression = None if args.compression == "none" else args.compression

    points, normals, area, topology, theta, z = build_cylinder_surface(
        radius=args.radius,
        length=args.length,
        n_theta=args.n_theta,
        n_z=args.n_z,
    )

    if output.exists():
        output.unlink()

    with h5py.File(output, "w") as h5:
        static = h5.create_group("static")
        static.create_dataset("points", data=points)
        static.create_dataset("normals", data=normals)
        static.create_dataset("area", data=area)
        static.create_dataset("topology", data=topology)

        static.attrs["geometry"] = "synthetic_cylinder_surface"
        static.attrs["fluctuation_model"] = "laminar_vortex_shedding_like"
        static.attrs["radius"] = args.radius
        static.attrs["length"] = args.length
        static.attrs["n_theta"] = args.n_theta
        static.attrs["n_z"] = args.n_z
        static.attrs["start_time"] = args.start_time
        static.attrs["shedding_frequency"] = args.shedding_frequency
        static.attrs["second_harmonic_strength"] = args.second_harmonic_strength
        static.attrs["spanwise_phase_strength"] = args.spanwise_phase_strength
        static.attrs["lobe_width"] = args.lobe_width

        for step in range(1, args.n_steps + 1):
            time = args.start_time + (step - 1) * args.dt
            p, p_dot = pressure_and_derivative(
                theta=theta,
                z=z,
                time=time,
                length=args.length,
                pressure_amplitude=args.pressure_amplitude,
                shedding_frequency=args.shedding_frequency,
                second_harmonic_strength=args.second_harmonic_strength,
                spanwise_phase_strength=args.spanwise_phase_strength,
                lobe_width=args.lobe_width,
            )

            group = h5.create_group(f"timestep_{step}")
            group.attrs["time"] = time
            group.attrs["DT"] = args.dt
            group.create_dataset("p", data=p, compression=compression)
            group.create_dataset("p_dot", data=p_dot, compression=compression)

            if step == 1 or step % 100 == 0 or step == args.n_steps:
                print(f"wrote timestep {step}/{args.n_steps}")

    if not args.no_xdmf:
        write_source_xdmf(
            xdmf_file=xdmf_file,
            hdf5_file=output,
            n_points=points.shape[0],
            n_quads=topology.shape[0],
            n_steps=args.n_steps,
            dt=args.dt,
            start_time=args.start_time,
        )
        print(f"wrote {xdmf_file}")

    print(f"wrote {output}")
    print(f"n_source_points = {points.shape[0]}")
    print(f"n_surface_quads = {topology.shape[0]}")
    print(f"n_steps = {args.n_steps}")
    print(f"dt = {args.dt}")
    print(f"start_time = {args.start_time}")
    print(f"shedding_frequency = {args.shedding_frequency}")


if __name__ == "__main__":
    main()
