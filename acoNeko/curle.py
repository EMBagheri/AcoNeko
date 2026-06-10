import numpy as np
import h5py
import matplotlib.pyplot as plt
import sys


class curle:

    def __init__(self, h5_filename, receiver_coords, c, l_ref, u_ref, rho_ref,
                 min_corner, max_corner, start=1, end=None, stride=1,
                 rotating_frame=False, omega=0.0, rotation_axis=None,
                 rotation_center=None, thickness=False):
        self.h5_filename = h5_filename
        self.receiver_coords = np.asarray(receiver_coords, dtype=np.float64)
        self.c = float(c)
        self.l_ref = float(l_ref)
        self.u_ref = float(u_ref)
        self.rho_ref = float(rho_ref)
        self.xMin, self.yMin, self.zMin = min_corner
        self.xMax, self.yMax, self.zMax = max_corner
        self.start = start
        self.end = end
        self.stride = stride

        self.rotating_frame = rotating_frame
        self.omega = float(omega)
        self.rotation_axis = np.array(
            [0.0, 0.0, 1.0] if rotation_axis is None else rotation_axis,
            dtype=np.float64
        )
        self.rotation_center = np.array(
            [0.0, 0.0, 0.0] if rotation_center is None else rotation_center,
            dtype=np.float64
        )
        self.thickness = thickness

        if self.rotating_frame:
            axis_norm = np.linalg.norm(self.rotation_axis)
            if axis_norm == 0.0:
                raise ValueError("rotation_axis must be non-zero when rotating_frame=True")
            self.rotation_axis /= axis_norm

        self.valid_timesteps = []
        self.tau = None
        self.DTau = None
        self.tstar = None
        self.dtau = None

        self.tmin_delay = None
        self.tmax_delay = None

        self.p_aco = None
        self.p_loading = None
        self.p_thickness = None
        self.progress = 0.0

        self.points = None
        self.normals = None
        self.normals_hat = None
        self.ds = None
        self.mask_domain = None

        self.v_src = None
        self.a_src = None
        self.M_src = None
        self.M_dot_src = None
        self.M2_src = None
        self.Mn_src = None
        self.vn_src = None
        self.vdotn_src = None


    def read_static_datasets(self):
        with h5py.File(self.h5_filename, 'r') as file:
            self.points = file['static/points'][:]
            self.normals = file['static/normals'][:]
            self.ds = file['static/area'][:]

    def create_mask(self):
        x, y, z = self.points[:, 0], self.points[:, 1], self.points[:, 2]
        self.mask_domain = (
            (x >= self.xMin) & (x <= self.xMax) &
            (y >= self.yMin) & (y <= self.yMax) &
            (z >= self.zMin) & (z <= self.zMax)
        )

        if not np.any(self.mask_domain):
            print("Fatal error: The specified min_corner and max_corner yield an empty source domain")
            sys.exit(1)

        self.points = self.points[self.mask_domain]
        self.normals = self.normals[self.mask_domain]
        self.ds = self.ds[self.mask_domain]

        n_mag = np.linalg.norm(self.normals, axis=1)
        self.normals_hat = self.normals / n_mag[:, np.newaxis]

    def load_source_times(self):
        tau = []
        dtau = []
        valid = []

        with h5py.File(self.h5_filename, 'r') as file:
            all_timesteps = sorted(
                int(key.split('_')[1])
                for key in file.keys()
                if key.startswith('timestep_')
            )

            if not all_timesteps:
                raise RuntimeError("No timestep_* groups found in source file")

            if self.end is None:
                self.end = all_timesteps[-1]

            for timestep in range(self.start, self.end + 1, self.stride):
                key = f'timestep_{timestep}'
                if key not in file:
                    print(f"Key {key} is not in the file")
                    continue
                if 'p' not in file[key] or 'p_dot' not in file[key]:
                    print(f"Key {key} is missing p or p_dot")
                    continue

                valid.append(timestep)
                tau.append(float(file[key].attrs['time']))
                dtau.append(float(file[key].attrs['DT']))

        if len(valid) < 2:
            raise RuntimeError("Need at least two valid timesteps for advanced-time interpolation")

        self.valid_timesteps = valid
        self.tau = np.asarray(tau, dtype=np.float64)
        self.DTau = np.asarray(dtau, dtype=np.float64)
        self.dtau = np.diff(self.tau)


    def rodrigues_rotation_matrix(self, theta):
        kx, ky, kz = self.rotation_axis
        K = np.array([
            [0.0, -kz,  ky],
            [kz,  0.0, -kx],
            [-ky, kx,  0.0]
        ], dtype=np.float64)

        I = np.eye(3, dtype=np.float64)
        R = I + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
        return R

    def get_rotated_receivers(self, receiver_coords, time_value):
        if not self.rotating_frame:
            return receiver_coords

        theta = self.omega * time_value
        R = self.rodrigues_rotation_matrix(theta)
        return (receiver_coords - self.rotation_center) @ R + self.rotation_center

    def precompute_body_frame_kinematics(self):
        if not self.rotating_frame:
            return

        xi = self.points - self.rotation_center[np.newaxis, :]
        omega_vec = self.omega * self.rotation_axis
        omega_arr = np.broadcast_to(omega_vec, xi.shape)

        self.v_src = np.cross(omega_arr, xi)
        self.a_src = np.cross(omega_arr, self.v_src)

        self.M_src = self.v_src / self.c
        self.M_dot_src = self.a_src / self.c

        self.M2_src = np.einsum('ij,ij->i', self.M_src, self.M_src)
        self.Mn_src = np.einsum('ij,ij->i', self.M_src, self.normals_hat)
        self.vn_src = np.einsum('ij,ij->i', self.v_src, self.normals_hat)

        self.vdotn_src = np.zeros_like(self.vn_src)


    def compute_distance_and_angle_batch(self, receiver_coords, source_points, source_normals_hat):
        r_vec = receiver_coords[:, np.newaxis, :] - source_points[np.newaxis, :, :]
        r_mag = np.linalg.norm(r_vec, axis=2)
        dot_product = np.einsum('rij,ij->ri', r_vec, source_normals_hat)
        cos_theta = dot_product / r_mag
        return r_mag, cos_theta

    def compute_rotating_geometry_batch(self, receiver_coords):
        r_vec = receiver_coords[:, np.newaxis, :] - self.points[np.newaxis, :, :]
        r_mag = np.linalg.norm(r_vec, axis=2)
        r_hat = r_vec / r_mag[:, :, np.newaxis]

        cos_theta = np.einsum('rij,ij->ri', r_hat, self.normals_hat)
        Mr = np.einsum('rij,ij->ri', r_hat, self.M_src)
        rhat_dot_Mdot = np.einsum('rij,ij->ri', r_hat, self.M_dot_src)

        return r_mag, cos_theta, Mr, rhat_dot_Mdot


    def calculate_loading_term_stationary(self, p, p_dot, r_mag, cos_theta):
        c_inv = 1.0 / self.c
        term1 = p_dot * c_inv + p / r_mag
        term2 = term1 * cos_theta
        loading_term = term2 / r_mag
        loading_term *= self.ds[np.newaxis, :]
        return loading_term

    def calculate_loading_term_rotating_full(self, p, p_dot, r_mag, cos_theta, Mr, rhat_dot_Mdot):
        one_minus_Mr = 1.0 - Mr
        den2 = one_minus_Mr ** 2
        den3 = one_minus_Mr ** 3
        r2 = r_mag ** 2

        p_row = p[np.newaxis, :]
        p_dot_row = p_dot[np.newaxis, :]
        Mn_row = self.Mn_src[np.newaxis, :]
        M2_row = self.M2_src[np.newaxis, :]

        term1 = (p_dot_row * cos_theta) / (self.c * r_mag * den2)
        term2 = (rhat_dot_Mdot * p_row * cos_theta) / (self.c * r_mag * den3)
        term3 = p_row * (cos_theta - Mn_row) / (r2 * den2)
        term4 = ((Mr - M2_row) * p_row * cos_theta) / (r2 * den3)

        return (term1 + term2 + term3 + term4) * self.ds[np.newaxis, :]

    def calculate_thickness_term_rotating_full(self, r_mag, Mr, rhat_dot_Mdot):
        one_minus_Mr = 1.0 - Mr
        den2 = one_minus_Mr ** 2
        den3 = one_minus_Mr ** 3
        r2 = r_mag ** 2

        vn_row = self.vn_src[np.newaxis, :]
        vdotn_row = self.vdotn_src[np.newaxis, :]
        M2_row = self.M2_src[np.newaxis, :]

        term1 = vdotn_row / (r_mag * den2)
        term2 = (vn_row * rhat_dot_Mdot) / (r_mag * den3)
        term3 = (self.c * vn_row * (Mr - M2_row)) / (r2 * den3)

        return (term1 + term2 + term3) * self.ds[np.newaxis, :]


    def compute_global_propagation_bounds(self, batch_size):
        tmin = np.inf
        tmax = -np.inf
        num_receivers = len(self.receiver_coords)

        if self.rotating_frame:
            for tau_j in self.tau:
                for batch_start in range(0, num_receivers, batch_size):
                    batch_end = min(batch_start + batch_size, num_receivers)
                    batch_receiver_coords = self.receiver_coords[batch_start:batch_end]
                    rotated_receivers = self.get_rotated_receivers(batch_receiver_coords, tau_j)
                    r_mag, _, _, _ = self.compute_rotating_geometry_batch(rotated_receivers)
                    delay = r_mag / self.c
                    tmin = min(tmin, float(np.min(delay)))
                    tmax = max(tmax, float(np.max(delay)))
        else:
            for batch_start in range(0, num_receivers, batch_size):
                batch_end = min(batch_start + batch_size, num_receivers)
                batch_receiver_coords = self.receiver_coords[batch_start:batch_end]
                r_mag, _ = self.compute_distance_and_angle_batch(
                    batch_receiver_coords, self.points, self.normals_hat
                )
                delay = r_mag / self.c
                tmin = min(tmin, float(np.min(delay)))
                tmax = max(tmax, float(np.max(delay)))

        self.tmin_delay = tmin
        self.tmax_delay = tmax

    def build_target_observer_time_grid(self):
        if len(self.tau) < 2:
            raise RuntimeError("Need at least two valid source times")

        self.tstar = self.tau[1:] + 0.5 * (self.tmax_delay + self.tmin_delay - self.dtau)

    @staticmethod
    def interpolate_to_target(target_time, t_prev, t_curr, f_prev, f_curr):
        denom = t_curr - t_prev
        denom_safe = np.where(np.abs(denom) > 1e-14, denom, np.nan)

        w_prev = (t_curr - target_time) / denom_safe
        w_curr = (target_time - t_prev) / denom_safe

        w_prev = np.clip(w_prev, 0.0, 1.0)
        w_curr = np.clip(w_curr, 0.0, 1.0)

        out = w_prev * f_prev + w_curr * f_curr
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


    def process_time_steps_stationary(self, file, batch_size):
        num_receivers = len(self.receiver_coords)
        num_intervals = len(self.tstar)
        completed_work = 0
        total_work = num_intervals * num_receivers

        timestep0 = self.valid_timesteps[0]
        key0 = f'timestep_{timestep0}'

        for batch_start in range(0, num_receivers, batch_size):
            batch_end = min(batch_start + batch_size, num_receivers)
            batch_receiver_coords = self.receiver_coords[batch_start:batch_end]

            r_mag, cos_theta = self.compute_distance_and_angle_batch(
                batch_receiver_coords, self.points, self.normals_hat
            )

            p_prev = file[key0]['p'][:][self.mask_domain]
            p_dot_prev = file[key0]['p_dot'][:][self.mask_domain]

            fL_prev = self.calculate_loading_term_stationary(
                p_prev, p_dot_prev, r_mag, cos_theta
            )
            fT_prev = np.zeros_like(fL_prev)
            t_adv_prev = self.tau[0] + r_mag / self.c

            for j in range(1, len(self.valid_timesteps)):
                timestep = self.valid_timesteps[j]
                key = f'timestep_{timestep}'

                p_curr = file[key]['p'][:][self.mask_domain]
                p_dot_curr = file[key]['p_dot'][:][self.mask_domain]

                fL_curr = self.calculate_loading_term_stationary(
                    p_curr, p_dot_curr, r_mag, cos_theta
                )
                fT_curr = np.zeros_like(fL_curr)
                t_adv_curr = self.tau[j] + r_mag / self.c

                target_t = self.tstar[j - 1]

                interp_L = self.interpolate_to_target(
                    target_t, t_adv_prev, t_adv_curr, fL_prev, fL_curr
                )
                interp_T = self.interpolate_to_target(
                    target_t, t_adv_prev, t_adv_curr, fT_prev, fT_curr
                )

                self.p_loading[batch_start:batch_end, j - 1] = np.sum(interp_L, axis=1)
                self.p_thickness[batch_start:batch_end, j - 1] = np.sum(interp_T, axis=1)
                self.p_aco[batch_start:batch_end, j - 1] = (
                    self.p_loading[batch_start:batch_end, j - 1]
                    + self.p_thickness[batch_start:batch_end, j - 1]
                )

                fL_prev = fL_curr
                fT_prev = fT_curr
                t_adv_prev = t_adv_curr

                completed_work += (batch_end - batch_start)
                self.progress = completed_work / total_work

    def process_time_steps_rotating(self, file, batch_size):
        num_receivers = len(self.receiver_coords)
        num_intervals = len(self.tstar)
        completed_work = 0
        total_work = num_intervals * num_receivers

        timestep0 = self.valid_timesteps[0]
        key0 = f'timestep_{timestep0}'
        tau0 = self.tau[0]

        for batch_start in range(0, num_receivers, batch_size):
            batch_end = min(batch_start + batch_size, num_receivers)
            batch_receiver_coords = self.receiver_coords[batch_start:batch_end]

            rotated_receivers_prev = self.get_rotated_receivers(batch_receiver_coords, tau0)
            r_mag_prev, cos_theta_prev, Mr_prev, rhat_dot_Mdot_prev = \
                self.compute_rotating_geometry_batch(rotated_receivers_prev)

            p_prev = file[key0]['p'][:][self.mask_domain]
            p_dot_prev = file[key0]['p_dot'][:][self.mask_domain]

            fL_prev = self.calculate_loading_term_rotating_full(
                p_prev, p_dot_prev, r_mag_prev, cos_theta_prev, Mr_prev, rhat_dot_Mdot_prev
            )
            if self.thickness:
                fT_prev = self.calculate_thickness_term_rotating_full(
                    r_mag_prev, Mr_prev, rhat_dot_Mdot_prev
                )
            else:
                fT_prev = np.zeros_like(fL_prev)

            t_adv_prev = tau0 + r_mag_prev / self.c

            for j in range(1, len(self.valid_timesteps)):
                timestep = self.valid_timesteps[j]
                key = f'timestep_{timestep}'
                tau_curr = self.tau[j]

                rotated_receivers_curr = self.get_rotated_receivers(batch_receiver_coords, tau_curr)
                r_mag_curr, cos_theta_curr, Mr_curr, rhat_dot_Mdot_curr = \
                    self.compute_rotating_geometry_batch(rotated_receivers_curr)

                p_curr = file[key]['p'][:][self.mask_domain]
                p_dot_curr = file[key]['p_dot'][:][self.mask_domain]

                fL_curr = self.calculate_loading_term_rotating_full(
                    p_curr, p_dot_curr, r_mag_curr, cos_theta_curr, Mr_curr, rhat_dot_Mdot_curr
                )
                if self.thickness:
                    fT_curr = self.calculate_thickness_term_rotating_full(
                        r_mag_curr, Mr_curr, rhat_dot_Mdot_curr
                    )
                else:
                    fT_curr = np.zeros_like(fL_curr)

                t_adv_curr = tau_curr + r_mag_curr / self.c
                target_t = self.tstar[j - 1]

                interp_L = self.interpolate_to_target(
                    target_t, t_adv_prev, t_adv_curr, fL_prev, fL_curr
                )
                interp_T = self.interpolate_to_target(
                    target_t, t_adv_prev, t_adv_curr, fT_prev, fT_curr
                )

                self.p_loading[batch_start:batch_end, j - 1] = np.sum(interp_L, axis=1)
                self.p_thickness[batch_start:batch_end, j - 1] = np.sum(interp_T, axis=1)
                self.p_aco[batch_start:batch_end, j - 1] = (
                    self.p_loading[batch_start:batch_end, j - 1]
                    + self.p_thickness[batch_start:batch_end, j - 1]
                )

                fL_prev = fL_curr
                fT_prev = fT_curr
                t_adv_prev = t_adv_curr

                completed_work += (batch_end - batch_start)
                self.progress = completed_work / total_work

    def process_time_steps(self, batch_size=None):
        self.read_static_datasets()
        self.create_mask()
        self.load_source_times()

        if batch_size is None:
            batch_size = len(self.receiver_coords)

        if self.rotating_frame:
            self.precompute_body_frame_kinematics()

        self.compute_global_propagation_bounds(batch_size=batch_size)
        self.build_target_observer_time_grid()

        num_receivers = len(self.receiver_coords)
        num_targets = len(self.tstar)

        self.p_aco = np.zeros((num_receivers, num_targets), dtype=np.float64)
        self.p_loading = np.zeros((num_receivers, num_targets), dtype=np.float64)
        self.p_thickness = np.zeros((num_receivers, num_targets), dtype=np.float64)

        with h5py.File(self.h5_filename, 'r') as file:
            if self.rotating_frame:
                self.process_time_steps_rotating(file, batch_size=batch_size)
            else:
                self.process_time_steps_stationary(file, batch_size=batch_size)

        self.tstar *= (self.l_ref / self.u_ref)

        pressure_scale = (self.rho_ref * self.u_ref ** 2) / (4 * np.pi)
        self.p_aco *= pressure_scale
        self.p_loading *= pressure_scale
        self.p_thickness *= pressure_scale

        return self.tstar, self.p_aco


    def plot_pressure_vs_time(self):
        plt.figure(figsize=(10, 6))
        for i, time_signal in enumerate(self.p_aco):
            plt.plot(self.tstar, time_signal, label=f'Acoustic pressure at observer {i+1}')
        plt.xlabel('Time [s]')
        plt.ylabel('Acoustic Pressure [Pa]')
        plt.title('Total Acoustic Pressure Signals vs. Time')
        plt.legend()
        plt.grid(True)
        plt.show()

        if self.p_thickness is not None:
            plt.figure(figsize=(10, 6))
            for i, time_signal in enumerate(self.p_thickness):
                plt.plot(self.tstar, time_signal, label=f'Thickness noise at observer {i+1}')
            plt.xlabel('Time [s]')
            plt.ylabel('Acoustic Pressure [Pa]')
            plt.title('Thickness Noise Signals vs. Time')
            plt.legend()
            plt.grid(True)
            plt.show()
