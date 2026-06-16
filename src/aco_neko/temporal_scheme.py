"""
Advanced time grid for source data with a fixed timestep.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from .data import PropagationBounds, SourceStep, SourceStepPair


Array = np.ndarray


@dataclass(frozen=True)
class OutputTime:
    time_index: int
    time_value: float
    previous_source_time: float
    current_source_time: float
    dt: float


@dataclass
class FixedDtTemporalScheme:
    """
    A class to map source timesteps with a fixed dt onto the advanced time grid t_star.

    Parameters
    ----------
    relative_tolerance : float, optional
        Relative tolerance for the dt checks and the grid index rounding (default is 1.0e-8).
    absolute_tolerance : float, optional
        Absolute tolerance for the dt checks, the grid index rounding and zero-length steps
        (default is 1.0e-12).
    """

    relative_tolerance: float = 1.0e-8
    absolute_tolerance: float = 1.0e-12
    t_star: Array = field(default_factory=lambda: np.empty(0, dtype=float))
    tau: Array = field(default_factory=lambda: np.empty(0, dtype=float))
    t_star_origin_value: float | None = None
    dt_effective: float | None = None
    bounds: PropagationBounds | None = None

    def initialize_from_tau(self, tau: Sequence[float] | Array, bounds: PropagationBounds) -> Array:
        tau_array = _as_time_vector(tau)
        dt = self.validate_fixed_dt(tau_array)

        self.tau = tau_array
        self.dt_effective = dt
        self.bounds = bounds
        self.t_star = self._build_t_star_from_current_times(tau_array[1:], dt, bounds)
        self.t_star_origin_value = float(self.t_star[0])
        return self.t_star

    def initialize_from_steps(self, steps: Iterable[object], bounds: PropagationBounds) -> Array:
        tau = [float(step.time) for step in steps]
        return self.initialize_from_tau(tau, bounds)

    def initialize_from_read_and_output_steps(
        self,
        read_steps: Iterable[object],
        output_steps: Iterable[object],
        bounds: PropagationBounds,
    ) -> Array:
        """
        Builds t_star from the output steps and keeps the times of the read steps as tau.
        Both sets of steps must have the same dt.
        """

        read_tau = _as_time_vector([float(step.time) for step in read_steps])
        output_tau = _as_time_vector([float(step.time) for step in output_steps])
        read_dt = self.validate_fixed_dt(read_tau)
        output_dt = self.validate_fixed_dt(output_tau)
        if not np.isclose(read_dt, output_dt, rtol=self.relative_tolerance, atol=self.absolute_tolerance):
            raise ValueError(
                "Read and output source windows use different dt values. "
                f"read_dt={read_dt:.16e}, output_dt={output_dt:.16e}."
            )

        self.tau = read_tau
        self.dt_effective = read_dt
        self.bounds = bounds
        self.t_star = self._build_t_star_from_current_times(output_tau[1:], read_dt, bounds)
        self.t_star_origin_value = float(self.t_star[0])
        return self.t_star

    def initialize_streaming(self, first_step: SourceStep, second_step: SourceStep, bounds: PropagationBounds) -> None:
        """
        Sets dt, the bounds and the origin of t_star from the first two steps of a streaming run.
        """

        dt = self.validate_step_pair(first_step.time, second_step.time)
        self.tau = np.array([first_step.time, second_step.time], dtype=float)
        self.dt_effective = dt
        self.bounds = bounds
        self.t_star = np.empty(0, dtype=float)
        self.t_star_origin_value = float(second_step.time) + self._time_shift(dt, bounds)

    def validate_fixed_dt(self, tau: Sequence[float] | Array) -> float:
        """
        Returns the mean dt of the source times and checks that every step has this dt.
        """

        tau_array = _as_time_vector(tau)
        dt_values = np.diff(tau_array)
        dt = float(np.mean(dt_values))
        if dt <= 0.0:
            raise ValueError("Source time vector must be strictly increasing.")
        if not np.allclose(dt_values, dt, rtol=self.relative_tolerance, atol=self.absolute_tolerance):
            raise ValueError(
                "Source time vector is not fixed-dt within tolerance. "
                f"min(dt)={float(np.min(dt_values)):.16e}, "
                f"max(dt)={float(np.max(dt_values)):.16e}, mean(dt)={dt:.16e}."
            )
        return dt

    def validate_step_pair(self, previous_time: float, current_time: float) -> float:
        """
        Returns the dt between two source times and checks it against the fixed dt.
        If no dt is set yet, this dt becomes the fixed dt.
        """

        dt = float(current_time) - float(previous_time)
        if dt <= 0.0:
            raise ValueError("Source steps must be strictly increasing in time.")

        if self.dt_effective is None:
            self.dt_effective = dt
            return dt

        if not np.isclose(dt, self.dt_effective, rtol=self.relative_tolerance, atol=self.absolute_tolerance):
            raise ValueError(
                "Streaming source dt changed. "
                f"expected {self.dt_effective:.16e}, got {dt:.16e}."
            )
        return dt

    def output_time_for_current_source_time(self, current_source_time: float) -> float:
        if self.dt_effective is None:
            raise RuntimeError("Temporal scheme has not been initialized with dt.")
        if self.bounds is None:
            raise RuntimeError("Temporal scheme has not been initialized with propagation bounds.")
        return float(current_source_time) + self._time_shift(self.dt_effective, self.bounds)

    def output_time_for_pair(self, previous_step: SourceStep, current_step: SourceStep, time_index: int) -> OutputTime:
        dt = self.validate_step_pair(previous_step.time, current_step.time)
        if self.bounds is None:
            raise RuntimeError("Temporal scheme has not been initialized with propagation bounds.")

        time_value = float(current_step.time) + self._time_shift(dt, self.bounds)
        return OutputTime(
            time_index=int(time_index),
            time_value=time_value,
            previous_source_time=float(previous_step.time),
            current_source_time=float(current_step.time),
            dt=dt,
        )

    def output_time_for_step_pair(self, step_pair: SourceStepPair, time_index: int) -> OutputTime:
        return self.output_time_for_pair(step_pair.previous, step_pair.current, time_index=time_index)

    def output_times_for_tau(self) -> Array:
        """
        Returns the advanced time grid t_star.
        """

        return np.asarray(self.t_star, dtype=float)

    def output_time_origin(self) -> float:
        """
        Returns the first time of the advanced time grid.
        """

        if self.t_star_origin_value is not None:
            return float(self.t_star_origin_value)
        if self.t_star.size > 0:
            return float(self.t_star[0])
        raise RuntimeError("Temporal scheme has not been initialized with an output-time origin.")

    def output_time_for_index(self, time_index: int) -> float:
        """
        Returns the advanced time of a grid index from the origin and dt.
        """

        if self.dt_effective is None:
            raise RuntimeError("Temporal scheme has not been initialized with dt.")
        return self.output_time_origin() + int(time_index) * float(self.dt_effective)

    def ready_output_index_stop(self, current_source_time: float) -> int:
        """
        Returns the exclusive stop index of the grid times that later source steps can no longer reach.
        """

        if self.dt_effective is None:
            raise RuntimeError("Temporal scheme has not been initialized with dt.")
        if self.bounds is None:
            raise RuntimeError("Temporal scheme has not been initialized with propagation bounds.")

        ready_time = float(current_source_time) + float(self.bounds.t_min_delay)
        return int(np.floor((ready_time - self.output_time_origin()) / float(self.dt_effective) - self.absolute_tolerance)) + 1

    def deposit_and_sum_over_source(
        self,
        previous_values: Array,
        current_values: Array,
        previous_advanced_times: Array,
        current_advanced_times: Array,
        *,
        output_index_min: int = 0,
        output_index_max: int | None = None,
    ) -> dict[int, Array]:
        previous_values = np.asarray(previous_values, dtype=float)
        current_values = np.asarray(current_values, dtype=float)
        if previous_values.shape != current_values.shape:
            raise ValueError("previous_values and current_values must have the same shape.")
        if previous_values.ndim != 2:
            raise ValueError("deposit_and_sum_over_source expects arrays with shape (n_observers, n_source).")

        n_observers, n_source = previous_values.shape
        if n_observers == 0 or n_source == 0:
            return {}
        if self.dt_effective is None:
            raise RuntimeError("Temporal scheme has not been initialized with dt.")

        origin = self.output_time_origin()
        dt = float(self.dt_effective)
        eps = max(float(self.absolute_tolerance), abs(dt) * float(self.relative_tolerance))

        t0 = np.asarray(previous_advanced_times, dtype=float)
        t1 = np.asarray(current_advanced_times, dtype=float)
        t0, t1, _ = np.broadcast_arrays(t0, t1, previous_values)

        denom = t1 - t0
        lower = np.minimum(t0, t1)
        upper = np.maximum(t0, t1)

        k_start = np.ceil((lower - origin) / dt - eps).astype(np.int64)
        k_end = np.floor((upper - origin - eps) / dt).astype(np.int64)

        k_start = np.maximum(k_start, int(output_index_min))
        if output_index_max is not None:
            k_end = np.minimum(k_end, int(output_index_max))

        valid_segment = np.isfinite(t0) & np.isfinite(t1) & (np.abs(denom) > self.absolute_tolerance) & (k_end >= k_start)
        if not np.any(valid_segment):
            return {}

        max_hits = int(np.max((k_end - k_start + 1)[valid_segment]))
        receiver_index = np.repeat(np.arange(n_observers, dtype=np.int64), n_source)

        t0_flat = t0.ravel()
        denom_flat = denom.ravel()
        prev_flat = previous_values.ravel()
        curr_flat = current_values.ravel()
        k_start_flat = k_start.ravel()
        k_end_flat = k_end.ravel()
        valid_flat = valid_segment.ravel()

        deposits: dict[int, Array] = {}
        for offset in range(max_hits):
            k = k_start_flat + offset
            mask = valid_flat & (k <= k_end_flat)
            if not np.any(mask):
                continue

            target = origin + k[mask].astype(float) * dt
            weight = (target - t0_flat[mask]) / denom_flat[mask]
            values = (1.0 - weight) * prev_flat[mask] + weight * curr_flat[mask]

            receivers = receiver_index[mask]
            for unique_k in np.unique(k[mask]):
                same_k = k[mask] == unique_k
                if int(unique_k) not in deposits:
                    deposits[int(unique_k)] = np.zeros(n_observers, dtype=float)
                np.add.at(deposits[int(unique_k)], receivers[same_k], values[same_k])

        return deposits

    def interpolate_between_steps(
        self,
        previous_values: Array,
        current_values: Array,
        previous_advanced_times: Array,
        current_advanced_times: Array,
        target_time: float,
        invalid_value: float = 0.0,
    ) -> Array:
        previous_values = np.asarray(previous_values, dtype=float)
        current_values = np.asarray(current_values, dtype=float)
        if previous_values.shape != current_values.shape:
            raise ValueError("previous_values and current_values must have the same shape.")

        t0 = np.asarray(previous_advanced_times, dtype=float)
        t1 = np.asarray(current_advanced_times, dtype=float)
        t0, t1, _ = np.broadcast_arrays(t0, t1, previous_values)

        denom = t1 - t0
        valid = np.abs(denom) > self.absolute_tolerance
        lower = np.minimum(t0, t1)
        upper = np.maximum(t0, t1)
        valid &= (target_time >= lower) & (target_time <= upper)

        output = np.full(previous_values.shape, float(invalid_value), dtype=float)
        weight = np.zeros(previous_values.shape, dtype=float)
        weight[valid] = (target_time - t0[valid]) / denom[valid]
        output[valid] = (1.0 - weight[valid]) * previous_values[valid] + weight[valid] * current_values[valid]
        return output

    def interpolate_and_sum_over_source(
        self,
        previous_values: Array,
        current_values: Array,
        previous_advanced_times: Array,
        current_advanced_times: Array,
        target_time: float,
    ) -> Array:
        interpolated = self.interpolate_between_steps(
            previous_values=previous_values,
            current_values=current_values,
            previous_advanced_times=previous_advanced_times,
            current_advanced_times=current_advanced_times,
            target_time=target_time,
            invalid_value=0.0,
        )
        return np.sum(interpolated, axis=-1)

    @staticmethod
    def _time_shift(dt: float, bounds: PropagationBounds) -> float:
        return 0.5 * (float(bounds.t_max_delay) + float(bounds.t_min_delay) - float(dt))

    @classmethod
    def _build_t_star_from_current_times(cls, current_times: Array, dt: float, bounds: PropagationBounds) -> Array:
        return np.asarray(current_times, dtype=float) + cls._time_shift(dt, bounds)




def _as_time_vector(tau: Sequence[float] | Array) -> Array:
    arr = np.asarray(tau, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError("tau must be a 1D array with at least two entries.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("tau contains non-finite values.")
    return arr
