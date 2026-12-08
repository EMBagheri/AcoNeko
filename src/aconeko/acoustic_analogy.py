"""
Curle for solid surfaces at rest and FW-H for permeable or rotating surfaces.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
import hashlib
import sys
from typing import Any

import numpy as np

from .data import AcousticBlock, AconekoConfig, SourceGeometry, SourceStep, SourceStepPair
from .geometry import GeometryBatch, RotatingReferenceFrameGeometryModel, rotation_matrix
from .profiling import TimeProfiler


Array = np.ndarray
_EPS = 1.0e-300

# Smallest 1-M_r allowed on the rotating surface
_MIN_ONE_MINUS_MR = 1.0e-3

# Warn of the missing quadrupole term above this Mach number
_QUADRUPOLE_ADVISORY_MACH = 0.3

_QUADRUPOLE_ADVISORY_EMITTED: list[bool] = [False]

_PHASE_DIVISIBILITY_TOLERANCE = 1.0e-9

_PHASE_GRID_TOLERANCE = 1.0e-6

_PHASE_CACHE_BYTE_BUDGET = 64 * 1024 * 1024


@dataclass
class AcousticAnalogy(ABC):
    """
    Base class of CurleAnalogy, PermeableFwhAnalogy and FwhAnalogy.
    """

    config: AconekoConfig
    profiler: TimeProfiler = field(default_factory=TimeProfiler)

    # Treat each surface of the source by itself
    separate_surfaces = False

    def __post_init__(self):
        self._kept_objects: dict[int, Any] = {}
        self._step_state_cache: dict[Any, Any] = {}

    @abstractmethod
    def compute_deposited_partials(
        self,
        *,
        source_geometry: SourceGeometry,
        step_pair: SourceStepPair,
        receiver_points: Array,
        observer_slice: slice,
        geometry_model: Any,
        temporal_scheme: Any,
        output_index_min: int = 0,
    ):
        """
        Deposits one pair of source steps on the output time grid.
        Returns one block for each grid index it reaches.
        """

        raise NotImplementedError

    def oriented_geometry(self, source_geometry: SourceGeometry):
        """
        Returns the source geometry with the normals into the fluid.
        """

        # Wall normals point out of the fluid, the analogies take them into the fluid
        return replace(source_geometry, normals=-source_geometry.normals)

    def print_memory_estimate(self, n_receiver_batch: int, n_source: int, n_source_local: int):
        """
        Prints the estimated memory of its arrays per rank, no output in the base class.
        """

    @property
    def sound_speed(self):
        value = float(self.config.acoustic_parameters.sound_speed)
        if value <= 0.0:
            raise ValueError("sound_speed must be positive.")
        return value

    @property
    def pressure_scale(self):
        params = self.config.acoustic_parameters
        return float(params.density_scale) * float(params.velocity_scale) ** 2 / (4.0 * np.pi)

    def _object_key(self, obj: Any) -> int:
        # Store the object to keep its id unique
        self._kept_objects[id(obj)] = obj
        return id(obj)

    def _step_states(self, key: Any, step_pair: SourceStepPair, compute):
        """
        States of the previous and the current step, the previous one taken from the last pair if its time matches.
        """

        cached = self._step_state_cache.get(key)
        if cached is not None and np.isclose(cached.time, float(step_pair.previous.time), rtol=1.0e-12, atol=1.0e-14):
            with self.profiler.section(f"{self.profile_name}.reuse_step_state"):
                state_prev = cached
        else:
            state_prev = compute(step_pair.previous)
        state_curr = compute(step_pair.current)
        self._step_state_cache[key] = state_curr
        return state_prev, state_curr

    @staticmethod
    def _block(time_index: int, temporal_scheme: Any, observer_slice: slice, p_loading: Array, p_thickness: Array | None = None):
        """
        Block of one grid index, p_acou is the loading term plus the thickness term.
        """

        return AcousticBlock(
            time_index=time_index,
            time_value=temporal_scheme.output_time_for_index(time_index),
            observer_slice=observer_slice,
            p_acou=p_loading if p_thickness is None else p_loading + p_thickness,
            p_loading=p_loading,
            p_thickness=p_thickness,
        )


@dataclass(frozen=True)
class StationaryDepositMap:
    """
    Deposit map of a surface at rest.
    The entries of source_index_sorted, weight_sorted and each array of coefficients are sorted by grid index and receiver.
    """

    source_index_sorted: Array
    weight_sorted: Array
    coefficients: tuple[Array, ...]
    reduce_starts: Array
    unique_base_index: Array
    unique_receiver_index: Array
    base_group_starts: Array


@dataclass(frozen=True)
class StationaryStepState:
    """
    Source terms of the map entries at one source time, in the order of source_index_sorted.
    """

    time: float
    terms: tuple[Array, ...]


@dataclass(frozen=True)
class RotatingStepPairDepositMap:
    """
    Deposit map of one step pair on the rotating surface.
    flat_index points into the arrays of shape (n_observers, n_source).
    bin_index combines the grid index offset and the receiver.
    """

    n_observers: int
    flat_index: Array
    weight: Array
    bin_index: Array
    time_index_min: int
    time_count: int
    occupied_time_offsets: Array

    @property
    def n_entries(self):
        return int(self.flat_index.size)


@dataclass(frozen=True)
class FwhCommonFactors:
    """
    r_mag, cos_theta, mr and the Doppler factors den2 and den3 at one source time.
    The receiver arrays have shape (n_observers, n_source).
    """

    r_mag: Array
    r2: Array
    cos_theta: Array
    mr: Array
    den2: Array
    den3: Array
    rhat_dot_mdot: Array
    rhat_dot_normal_rotation: Array
    area: Array
    mn: Array
    m2: Array
    vn: Array
    vdotn: Array


@dataclass(frozen=True)
class FwhStepState:
    """
    t_adv, loading and thickness of one source step, shape (n_observers, n_source).
    """

    time: float
    t_adv: Array
    loading: Array
    thickness: Array | None


@dataclass
class StationaryAnalogy(AcousticAnalogy):
    """
    Base class of CurleAnalogy and PermeableFwhAnalogy for a surface at rest.
    The deposit map of each receiver batch is built once, at the first source time.
    """

    def __post_init__(self):
        super().__post_init__()
        self._stationary_deposit_maps: dict[tuple, StationaryDepositMap] = {}

    def compute_deposited_partials(
        self,
        *,
        source_geometry: SourceGeometry,
        step_pair: SourceStepPair,
        receiver_points: Array,
        observer_slice: slice,
        geometry_model: Any,
        temporal_scheme: Any,
        output_index_min: int = 0,
    ):
        """
        Deposits the source terms of one step pair with the deposit map of the surface.
        """

        pair_index = self._source_pair_index(step_pair, temporal_scheme)
        with self.profiler.section(f"{self.profile_name}.get_stationary_deposit_map"):
            deposit_map = self._get_stationary_deposit_map(
                source_geometry=source_geometry,
                receiver_points=receiver_points,
                observer_slice=observer_slice,
                geometry_model=geometry_model,
                temporal_scheme=temporal_scheme,
            )

        # Entries from the first grid index that is not flushed yet
        base_start = int(np.searchsorted(deposit_map.unique_base_index, int(output_index_min) - pair_index, side="left"))
        if base_start >= deposit_map.unique_base_index.size:
            return []
        group_start = int(deposit_map.base_group_starts[base_start])
        sorted_start = int(deposit_map.reduce_starts[group_start])

        with self.profiler.section(f"{self.profile_name}.compute_{self.terms_name}_from_cached_map"):
            state_prev, state_curr = self._step_states(
                self._object_key(deposit_map),
                step_pair,
                lambda step: self._compute_step_state(deposit_map, source_geometry, step),
            )
            weight = deposit_map.weight_sorted[sorted_start:]
            with self.profiler.section(f"{self.profile_name}.interpolate_cached_states"):
                terms_sorted = [
                    (1.0 - weight) * previous[sorted_start:] + weight * current[sorted_start:]
                    for previous, current in zip(state_prev.terms, state_curr.terms)
                ]

        local_reduce_starts = deposit_map.reduce_starts[group_start:] - sorted_start
        with self.profiler.section(f"{self.profile_name}.grouped_reduceat_deposits"):
            reduced_terms = [np.add.reduceat(values, local_reduce_starts) for values in terms_sorted]

        unique_receiver = deposit_map.unique_receiver_index[group_start:]
        base_index = deposit_map.unique_base_index[base_start:]
        base_group_starts = deposit_map.base_group_starts[base_start:] - group_start

        for values in reduced_terms:
            values *= self.pressure_scale
        blocks: list[AcousticBlock] = []
        with self.profiler.section(f"{self.profile_name}.assemble_deposit_blocks"):
            for local_base_pos, base in enumerate(base_index):
                key_start = int(base_group_starts[local_base_pos])
                key_stop = int(base_group_starts[local_base_pos + 1])
                receivers = unique_receiver[key_start:key_stop]

                pressures = []
                for values in reduced_terms:
                    pressure = np.zeros(receiver_points.shape[0], dtype=float)
                    pressure[receivers] = values[key_start:key_stop]
                    pressures.append(pressure)
                time_index = int(pair_index + int(base))
                blocks.append(self._block(time_index, temporal_scheme, observer_slice, *pressures))

        return blocks

    @abstractmethod
    def _coefficients(self, geom: GeometryBatch, r_mag: Array):
        """
        Coefficients of the source terms for each receiver and source point.
        """

    @abstractmethod
    def _step_terms(self, deposit_map: StationaryDepositMap, source_geometry: SourceGeometry, source_step: SourceStep):
        """
        Source terms of the map entries at one source step.
        """

    def _compute_step_state(
        self,
        deposit_map: StationaryDepositMap,
        source_geometry: SourceGeometry,
        source_step: SourceStep,
    ):
        with self.profiler.section(f"{self.profile_name}.compute_step_state"):
            terms = self._step_terms(deposit_map, source_geometry, source_step)

        return StationaryStepState(time=float(source_step.time), terms=terms)

    def _get_stationary_deposit_map(
        self,
        *,
        source_geometry: SourceGeometry,
        receiver_points: Array,
        observer_slice: slice,
        geometry_model: Any,
        temporal_scheme: Any,
    ):
        start = 0 if observer_slice.start is None else int(observer_slice.start)
        stop = int(observer_slice.stop)
        key = (
            self._object_key(source_geometry),
            start,
            stop,
            _array_cache_fingerprint(receiver_points),
            float(temporal_scheme.output_time_origin()),
            float(temporal_scheme.dt_effective),
            float(temporal_scheme.tau[0]),
            self.sound_speed,
            geometry_model.propagation_cache_key(),
        )

        cached = self._stationary_deposit_maps.get(key)
        if cached is not None:
            return cached

        geom = geometry_model.compute_geometry_at_time(
            source_geometry=source_geometry,
            observer_points=receiver_points,
            time=float(temporal_scheme.tau[0]),
        )
        r_mag = _safe_distance(geom.r_mag)
        coefficients = self._coefficients(geom, r_mag)

        dt = float(temporal_scheme.dt_effective)
        origin = float(temporal_scheme.output_time_origin())
        tau0 = float(temporal_scheme.tau[0])
        eps_seconds = max(
            float(temporal_scheme.absolute_tolerance),
            abs(dt) * float(temporal_scheme.relative_tolerance),
        )

        # Grid index after the advanced time of the first source step
        delay = r_mag / self.sound_speed
        t0 = tau0 + delay
        base_index = np.ceil((t0 - origin - eps_seconds) / dt).astype(np.int64)
        end_index = np.floor((t0 + dt - origin - eps_seconds) / dt).astype(
            np.int64
        )
        valid = np.isfinite(t0) & (end_index >= base_index)

        n_observers = int(receiver_points.shape[0])
        n_source = int(source_geometry.points.shape[0])

        valid_idx = np.flatnonzero(valid.ravel())
        coefficients_flat = [
            values.reshape((n_observers * n_source,) + values.shape[2:])[valid_idx] for values in coefficients
        ]
        if valid_idx.size == 0:
            deposit_map = StationaryDepositMap(
                source_index_sorted=np.empty(0, dtype=np.int64),
                weight_sorted=np.empty(0, dtype=float),
                coefficients=tuple(coefficients_flat),
                reduce_starts=np.empty(0, dtype=np.int64),
                unique_base_index=np.empty(0, dtype=np.int64),
                unique_receiver_index=np.empty(0, dtype=np.int64),
                base_group_starts=np.array([0], dtype=np.int64),
            )
            self._stationary_deposit_maps[key] = deposit_map
            return deposit_map

        base_flat = base_index.ravel()[valid_idx]
        receiver_flat = valid_idx // n_source
        source_flat = valid_idx % n_source
        t0_flat = t0.ravel()[valid_idx]
        target_time = origin + base_flat.astype(float) * dt
        weight_flat = np.clip((target_time - t0_flat) / dt, 0.0, 1.0)

        # Sort the entries by grid index and receiver
        combined_key = base_flat * n_observers + receiver_flat
        order = np.argsort(combined_key, kind="mergesort")
        combined_sorted = combined_key[order]

        group_start_mask = np.empty(combined_sorted.size, dtype=bool)
        group_start_mask[0] = True
        group_start_mask[1:] = combined_sorted[1:] != combined_sorted[:-1]
        reduce_starts = np.flatnonzero(group_start_mask).astype(np.int64)
        unique_keys = combined_sorted[reduce_starts]
        unique_base_by_group = (unique_keys // n_observers).astype(np.int64)
        unique_receiver_index = (unique_keys % n_observers).astype(np.int64)

        base_start_mask = np.empty(unique_base_by_group.size, dtype=bool)
        base_start_mask[0] = True
        base_start_mask[1:] = unique_base_by_group[1:] != unique_base_by_group[:-1]
        base_group_starts = np.flatnonzero(base_start_mask).astype(np.int64)
        unique_base_index = unique_base_by_group[base_group_starts]
        base_group_starts = np.concatenate(
            [base_group_starts, np.array([unique_base_by_group.size], dtype=np.int64)]
        )

        deposit_map = StationaryDepositMap(
            source_index_sorted=source_flat[order],
            weight_sorted=weight_flat[order],
            coefficients=tuple(values[order] for values in coefficients_flat),
            reduce_starts=reduce_starts,
            unique_base_index=unique_base_index,
            unique_receiver_index=unique_receiver_index,
            base_group_starts=base_group_starts,
        )
        self._stationary_deposit_maps[key] = deposit_map
        return deposit_map

    @staticmethod
    def _source_pair_index(step_pair: SourceStepPair, temporal_scheme: Any):
        if temporal_scheme.dt_effective is None:
            raise RuntimeError("Temporal scheme has not been initialized with dt.")
        if temporal_scheme.tau.size < 1:
            raise RuntimeError("Temporal scheme does not contain the first source time.")

        raw_index = (float(step_pair.previous.time) - float(temporal_scheme.tau[0])) / float(temporal_scheme.dt_effective)
        pair_index = int(round(raw_index))
        if not np.isclose(raw_index, pair_index, rtol=temporal_scheme.relative_tolerance, atol=temporal_scheme.absolute_tolerance):
            raise ValueError(f"Could not map source time {step_pair.previous.time:.16e} to a fixed-dt pair index.")
        return pair_index


@dataclass
class CurleAnalogy(StationaryAnalogy):
    """
    Curle analogy for a solid surface at rest.
    Only the loading term is computed.
    """

    # Names of its timed sections
    profile_name = "curle"
    terms_name = "loading"

    def _coefficients(self, geom: GeometryBatch, r_mag: Array):
        cos_theta = _cos_theta_with_unit_normals(geom)
        area = geom.source_area[None, :]

        # Coefficients of p_dot and p in the loading integrand
        p_dot_coeff = cos_theta * area / (self.sound_speed * r_mag)
        p_coeff = cos_theta * area / (r_mag * r_mag)
        return p_coeff, p_dot_coeff

    def _step_terms(self, deposit_map: StationaryDepositMap, source_geometry: SourceGeometry, source_step: SourceStep):
        source_indices = deposit_map.source_index_sorted
        p = np.asarray(source_step.p, dtype=float)[source_indices]
        p_dot = np.asarray(source_step.p_dot, dtype=float)[source_indices]
        p_coeff_sorted, p_dot_coeff_sorted = deposit_map.coefficients
        return (p * p_coeff_sorted + p_dot * p_dot_coeff_sorted,)


@dataclass
class PermeableFwhAnalogy(StationaryAnalogy):
    """
    FW-H analogy for a permeable surface at rest.
    The source steps hold p, u and rho with their time derivatives.
    """

    # Names of its timed sections
    profile_name = "permeable_fwh"
    terms_name = "sources"

    separate_surfaces = True

    def oriented_geometry(self, source_geometry: SourceGeometry):
        return source_geometry

    def print_memory_estimate(self, n_receiver_batch: int, n_source: int, n_source_local: int):
        n_entries = int(n_receiver_batch) * int(n_source_local)
        coefficient_bytes = n_entries * 7 * np.dtype(float).itemsize
        print(
            "[aconeko] INFO: permeable FWH deposit map "
            "per rank: "
            f"n_receiver_batch={n_receiver_batch}, n_source_local={n_source_local}, "
            f"n_entries={n_entries}, 7 arrays, "
            f"approximately {_format_bytes(coefficient_bytes)}.",
            flush=True,
        )

    def _coefficients(self, geom: GeometryBatch, r_mag: Array):
        area = geom.source_area[None, :]

        # Coefficients of the loading vector, its rate and the thickness source
        loading_coeff = geom.r_hat * area[:, :, None] / (r_mag[:, :, None] ** 2)
        loading_rate_coeff = (
            geom.r_hat * area[:, :, None] / (self.sound_speed * r_mag[:, :, None])
        )
        thickness_coeff = area / r_mag
        return loading_coeff, loading_rate_coeff, thickness_coeff

    def _step_terms(self, deposit_map: StationaryDepositMap, source_geometry: SourceGeometry, source_step: SourceStep):
        loading, loading_dot, thickness_source = self._source_terms(
            source_normals=source_geometry.normals,
            n_source=source_geometry.points.shape[0],
            source_step=source_step,
        )
        source_indices = deposit_map.source_index_sorted
        loading_coeff_sorted, loading_rate_coeff_sorted, thickness_coeff_sorted = deposit_map.coefficients
        loading_sorted = np.sum(
            loading_dot[source_indices] * loading_rate_coeff_sorted
            + loading[source_indices] * loading_coeff_sorted,
            axis=1,
        )
        thickness_sorted = (
            thickness_source[source_indices] * thickness_coeff_sorted
        )
        return loading_sorted, thickness_sorted

    def _source_terms(
        self,
        *,
        source_normals: Array,
        n_source: int,
        source_step: SourceStep,
    ):
        """
        Loading vector, its time derivative and the rate of the normal mass flux of each source point.
        """
        if source_step.u is None or source_step.u_dot is None:
            raise ValueError("PermeableFwhAnalogy requires SourceStep.u and SourceStep.u_dot.")
        if source_step.rho is None or source_step.rho_dot is None:
            raise ValueError(
                "PermeableFwhAnalogy requires SourceStep.rho and SourceStep.rho_dot "
                "after reader defaults are applied."
            )

        u = self._source_vector(source_step.u, n_source)
        u_dot = self._source_vector(source_step.u_dot, n_source)
        rho = _source_row_from_size(source_step.rho, n_source)[0]
        rho_dot = _source_row_from_size(source_step.rho_dot, n_source)[0]
        p = _source_row_from_size(source_step.p, n_source)[0]
        p_dot = _source_row_from_size(source_step.p_dot, n_source)[0]

        normal_hat = _unit_normals(source_normals)
        u_n = np.einsum("sj,sj->s", u, normal_hat)
        u_n_dot = np.einsum("sj,sj->s", u_dot, normal_hat)

        # Pressure and momentum flux through the surface
        loading = p[:, None] * normal_hat + rho[:, None] * u * u_n[:, None]
        loading_dot = (
            p_dot[:, None] * normal_hat
            + rho_dot[:, None] * u * u_n[:, None]
            + rho[:, None] * (u_dot * u_n[:, None] + u * u_n_dot[:, None])
        )

        # Rate of the mass flux through the surface
        thickness_source = rho_dot * u_n + rho * u_n_dot
        return loading, loading_dot, thickness_source

    @staticmethod
    def _source_vector(values: Array, n_source: int):
        values = np.asarray(values, dtype=float)
        expected_shape = (int(n_source), 3)
        if values.shape != expected_shape:
            raise ValueError(f"source array must have shape {expected_shape}, got {values.shape}.")
        return values


@dataclass(frozen=True)
class _PhaseEntry:

    rotation: Array
    factors: "FwhCommonFactors"
    thickness: Array | None
    nbytes: int


@dataclass
class _PhaseKeyState:

    n_period: int
    dt: float
    time_reference: float
    entries: dict[int, _PhaseEntry] = field(default_factory=dict)
    nbytes: int = 0
    hits: int = 0
    armed: bool = True


class _RotatingPhaseCache:
    """
    Factors of the rotating surface stored for each phase of a revolution.
    An entry is reused only if its rotation matrix is equal to the current one.
    """

    def __init__(self):
        self._keys: dict[tuple, _PhaseKeyState] = {}
        self._unusable: set[tuple] = set()

    @staticmethod
    def _period_steps(omega: float, dt: float):

        if not np.isfinite(omega) or not np.isfinite(dt) or omega == 0.0 or dt <= 0.0:
            return None
        period = 2.0 * np.pi / abs(float(omega))
        raw = period / float(dt)
        if not np.isfinite(raw) or raw < 2.0:
            return None
        n_period = int(round(raw))
        if n_period < 2:
            return None
        if abs(raw - n_period) > _PHASE_DIVISIBILITY_TOLERANCE * n_period:
            return None
        return n_period

    def _disarm(self, state: _PhaseKeyState):
        state.armed = False
        state.entries.clear()
        state.nbytes = 0

    def lookup(
        self,
        *,
        key: tuple,
        geometry_model: RotatingReferenceFrameGeometryModel,
        time: float,
        dt: float,
    ):

        if key in self._unusable:
            return None, None

        state = self._keys.get(key)
        if state is None:
            n_period = self._period_steps(float(geometry_model.rotating_frame.omega), dt)
            if n_period is None:
                self._unusable.add(key)
                return None, None
            state = _PhaseKeyState(n_period=n_period, dt=float(dt), time_reference=float(time))
            self._keys[key] = state
        if not state.armed:
            return None, None
        if float(dt) != state.dt:
            self._disarm(state)
            return None, None

        raw = (float(time) - state.time_reference) / state.dt
        index = int(round(raw))
        if abs(raw - index) > _PHASE_GRID_TOLERANCE:
            self._disarm(state)
            return None, None
        phase = index % state.n_period

        rotation = rotation_matrix(geometry_model.axis, geometry_model.rotation_phase(time))
        slot = (key, phase, rotation)

        entry = state.entries.get(phase)
        if (
            entry is not None
            and np.array_equal(entry.rotation, rotation)
        ):
            state.hits += 1
            return slot, entry

        return slot, None

    def store(self, slot, *, factors: "FwhCommonFactors", thickness: Array | None):
        if slot is None:
            return
        key, phase, rotation = slot
        state = self._keys.get(key)
        if state is None or not state.armed:
            return
        nbytes = sum(int(value.nbytes) for value in vars(factors).values() if isinstance(value, np.ndarray))
        if thickness is not None:
            nbytes += int(np.asarray(thickness).nbytes)
        if state.nbytes + nbytes > _PHASE_CACHE_BYTE_BUDGET:
            return
        previous = state.entries.get(phase)
        if previous is not None:
            state.nbytes -= previous.nbytes
        state.entries[phase] = _PhaseEntry(
            rotation=rotation,
            factors=factors,
            thickness=thickness,
            nbytes=nbytes,
        )
        state.nbytes += nbytes


@dataclass
class FwhAnalogy(AcousticAnalogy):
    """
    Farassat 1A form of FW-H for a solid surface that rotates around a fixed axis.
    The thickness term is computed if rotating_frame.thickness_noise is set.
    """

    # Names of its timed sections
    profile_name = "fwh"

    def __post_init__(self):
        super().__post_init__()
        self._fwh_kinematics_cache: dict[tuple, dict[str, Array]] = {}
        self._phase_cache = _RotatingPhaseCache()

    def compute_deposited_partials(
        self,
        *,
        source_geometry: SourceGeometry,
        step_pair: SourceStepPair,
        receiver_points: Array,
        observer_slice: slice,
        geometry_model: Any,
        temporal_scheme: Any,
        output_index_min: int = 0,
    ):
        """
        Spreads the loading and thickness of one step pair over the grid indices between their advanced times.
        """

        if not isinstance(geometry_model, RotatingReferenceFrameGeometryModel):
            raise TypeError("FwhAnalogy requires RotatingReferenceFrameGeometryModel.")

        phase_key = (
            self._object_key(source_geometry),
            self._object_key(geometry_model),
            _array_cache_fingerprint(receiver_points),
            bool(self.config.rotating_frame.thickness_noise),
            float(self.sound_speed),
            geometry_model.propagation_cache_key(),
        )
        start = 0 if observer_slice.start is None else int(observer_slice.start)
        state_prev, state_curr = self._step_states(
            (phase_key, start, int(observer_slice.stop)),
            step_pair,
            lambda step: self._compute_fwh_step_state(
                phase_key=phase_key,
                source_geometry=source_geometry,
                source_step=step,
                receiver_points=receiver_points,
                geometry_model=geometry_model,
            ),
        )

        with self.profiler.section("fwh.build_rotating_deposit_map"):
            deposit_map = self._build_rotating_step_pair_deposit_map(
                previous_advanced_times=state_prev.t_adv,
                current_advanced_times=state_curr.t_adv,
                temporal_scheme=temporal_scheme,
                output_index_min=output_index_min,
            )

        if deposit_map.n_entries == 0:
            return []

        with self.profiler.section("fwh.apply_deposit_combined"):
            loading_deposits, thickness_deposits = self._apply_rotating_deposit_map_pair(
                deposit_map=deposit_map,
                previous_loading=state_prev.loading,
                current_loading=state_curr.loading,
                previous_thickness=state_prev.thickness,
                current_thickness=state_curr.thickness,
            )

        blocks: list[AcousticBlock] = []
        zero = np.zeros(receiver_points.shape[0], dtype=float)
        all_time_indices = sorted(set(loading_deposits) | set(thickness_deposits))
        with self.profiler.section("fwh.assemble_deposit_blocks"):
            for time_index in all_time_indices:
                p_loading = self.pressure_scale * loading_deposits.get(time_index, zero)
                p_thickness = self.pressure_scale * thickness_deposits.get(time_index, zero)
                blocks.append(self._block(int(time_index), temporal_scheme, observer_slice, p_loading, p_thickness))
        return blocks

    def print_memory_estimate(self, n_receiver_batch: int, n_source: int, n_source_local: int):
        bytes_per_array = int(n_receiver_batch) * int(n_source) * np.dtype(float).itemsize
        working_array_count = 12 #Arrays of shape (n_receiver_batch, n_source)
        working_bytes = bytes_per_array * working_array_count
        print(
            "[aconeko] INFO: FWH estimated temporary array size per rank: "
            f"n_receiver_batch={n_receiver_batch}, n_source={int(n_source)}, "
            f"one_array={_format_bytes(bytes_per_array)}, "
            f"roughly {_format_bytes(working_bytes)}.",
            flush=True,
        )
        if working_bytes >= 2 * 1024**3 and self.config.streaming.observer_batch_size is None:
            print(
                "[aconeko] INFO: FWH temporary memory may be too large, "
                "consider setting streaming.observer_batch_size to smaller values",
                flush=True,
            )

    def _source_kinematics(
        self,
        source_geometry: SourceGeometry,
        geometry_model: RotatingReferenceFrameGeometryModel,
    ):
        """
        Velocity, acceleration and Mach number of each source point in a rigid rotation around the axis.
        The surface Mach number must stay below one.
        """
        key = (
            self._object_key(source_geometry),
            self._object_key(geometry_model),
            float(self.sound_speed),
        )
        cached = self._fwh_kinematics_cache.get(key)
        if cached is not None:
            return cached

        with self.profiler.section("fwh.rotating_source_kinematics"):
            sound_speed = self.sound_speed
            points = np.asarray(source_geometry.points, dtype=float)
            normal_hat = _unit_normals(source_geometry.normals)
            rel = points - geometry_model.center[None, :]
            omega = geometry_model.omega_vector
            velocity = np.cross(omega[None, :], rel)
            acceleration = np.cross(omega[None, :], velocity)
            # Rate of change of the unit normals
            normal_rotation = np.cross(omega[None, :], normal_hat)

            mach = velocity / sound_speed
            mach_squared = np.einsum("sj,sj->s", mach, mach)
            if not np.all(np.isfinite(mach_squared)) or np.any(mach_squared >= 1.0):
                maximum = float(np.sqrt(np.max(mach_squared)))
                raise ValueError(
                    "rotating FW-H surface |v|/c must be finite and below 1, "
                    f"got max(|v|/c)={maximum:.17g}"
                )
            max_mach = float(np.sqrt(np.max(mach_squared)))
            if max_mach > _QUADRUPOLE_ADVISORY_MACH and not _QUADRUPOLE_ADVISORY_EMITTED[0]:
                _QUADRUPOLE_ADVISORY_EMITTED[0] = True
                print(
                    "[aconeko] WARNING: rotating FW-H has no quadrupole term, and the "
                    f"surface reaches |v|/c={max_mach:.3g}, above {_QUADRUPOLE_ADVISORY_MACH}.",
                    file=sys.stderr,
                )
            mach_dot = acceleration / sound_speed
            kinematics = {
                "velocity": velocity,
                "acceleration": acceleration,
                "mach": mach,
                "mach_dot": mach_dot,
                "mach_squared": mach_squared,
                "normal_mach": np.einsum("sj,sj->s", mach, normal_hat),
                "normal_velocity": np.einsum("sj,sj->s", velocity, normal_hat),
                "normal_velocity_dot": np.zeros(points.shape[0], dtype=float),
                "normal_rotation": normal_rotation,
            }
        self._fwh_kinematics_cache[key] = kinematics
        return kinematics

    def _compute_fwh_step_state(
        self,
        *,
        phase_key: tuple,
        source_geometry: SourceGeometry,
        source_step: SourceStep,
        receiver_points: Array,
        geometry_model: RotatingReferenceFrameGeometryModel,
    ):
        """
        Computes t_adv, loading and thickness of one source step.
        Factors stored for this phase of the revolution are reused.
        """

        with self.profiler.section("fwh.compute_step_state"):
            # Arm the phase grid at the first source step
            geometry_model.arm_uniform_phase_grid(
                dt=float(source_step.dt),
                time_reference=float(source_step.time),
            )

            slot, entry = self._phase_cache.lookup(
                key=phase_key,
                geometry_model=geometry_model,
                time=float(source_step.time),
                dt=float(source_step.dt),
            )

            if entry is not None:
                with self.profiler.section("fwh.reuse_phase_geometry"):
                    factors = entry.factors
                    thickness = entry.thickness
            else:
                with self.profiler.section("fwh.compute_geometry_step"):
                    geometry = geometry_model.compute_geometry_at_time(
                        source_geometry=source_geometry,
                        observer_points=receiver_points,
                        time=source_step.time,
                    )

                kinematics = self._source_kinematics(source_geometry, geometry_model)

                with self.profiler.section("fwh.common_factors_step"):
                    factors = self._fwh_common_factors(geometry, kinematics)

                if self.config.rotating_frame.thickness_noise:
                    with self.profiler.section("fwh.thickness_integrand_step"):
                        thickness = self._thickness_integrand_from_factors(factors)
                else:
                    thickness = None

                self._phase_cache.store(slot, factors=factors, thickness=thickness)

            with self.profiler.section("fwh.loading_integrand_step"):
                loading = self._loading_integrand_from_factors(factors, source_step)

            # Advanced time of each receiver and source point
            t_adv = float(source_step.time) + factors.r_mag / self.sound_speed

        return FwhStepState(
            time=float(source_step.time),
            t_adv=t_adv,
            loading=loading,
            thickness=thickness,
        )

    def _build_rotating_step_pair_deposit_map(
        self,
        *,
        previous_advanced_times: Array,
        current_advanced_times: Array,
        temporal_scheme: Any,
        output_index_min: int = 0,
    ):
        """
        Grid indices and weights of each segment between t_adv of the previous and the current step.
        """

        if temporal_scheme.dt_effective is None:
            raise RuntimeError("Temporal scheme has not been initialized with dt.")

        t0 = np.asarray(previous_advanced_times, dtype=float)
        t1 = np.asarray(current_advanced_times, dtype=float)
        if t0.shape != t1.shape or t0.ndim != 2:
            raise ValueError("advanced-time arrays must have matching shape (n_observers, n_source).")

        n_observers, n_source = t0.shape
        if n_observers == 0 or n_source == 0:
            return _empty_rotating_deposit_map(n_observers)

        origin = float(temporal_scheme.output_time_origin())
        dt = float(temporal_scheme.dt_effective)
        eps_seconds = max(
            float(temporal_scheme.absolute_tolerance),
            abs(dt) * float(temporal_scheme.relative_tolerance),
        )

        denom = t1 - t0
        lower = np.minimum(t0, t1)
        upper = np.maximum(t0, t1)

        robust_start = np.ceil(
            (lower - origin - eps_seconds) / dt
        ).astype(np.int64)
        robust_end = np.floor(
            (upper - origin - eps_seconds) / dt
        ).astype(np.int64)

        robust_start = np.maximum(robust_start, int(output_index_min))

        valid = np.isfinite(t0) & np.isfinite(t1) & (np.abs(denom) > temporal_scheme.absolute_tolerance) & (robust_end >= robust_start)
        if not np.any(valid):
            return _empty_rotating_deposit_map(n_observers)

        t0_flat = t0.ravel()
        denom_flat = denom.ravel()
        start_flat = robust_start.ravel()
        end_flat = robust_end.ravel()
        valid_flat = valid.ravel()

        flat_index_all = np.arange(t0_flat.size, dtype=np.int64)
        hit_count = end_flat - start_flat + 1
        valid_hit_count = hit_count[valid_flat].astype(np.int64, copy=False)
        total_entries = int(np.sum(valid_hit_count))
        if total_entries <= 0:
            return _empty_rotating_deposit_map(n_observers)

        flat_index = np.empty(total_entries, dtype=np.int64)
        time_index = np.empty(total_entries, dtype=np.int64)
        weight = np.empty(total_entries, dtype=float)
        write_pos = 0

        # Segments with one grid index
        single_hit = valid_flat & (hit_count == 1)
        n_single = int(np.count_nonzero(single_hit))
        if n_single:
            out = slice(write_pos, write_pos + n_single)
            idx = flat_index_all[single_hit]
            k_selected = start_flat[single_hit].astype(np.int64, copy=False)
            flat_index[out] = idx
            time_index[out] = k_selected
            target_time = origin + k_selected.astype(float) * dt
            weight[out] = (target_time - t0_flat[single_hit]) / denom_flat[single_hit]
            write_pos += n_single

        # Segments with two grid indices
        two_hit = valid_flat & (hit_count == 2)
        n_two = int(np.count_nonzero(two_hit))
        if n_two:
            idx = flat_index_all[two_hit]
            start_selected = start_flat[two_hit].astype(np.int64, copy=False)
            end_selected = end_flat[two_hit].astype(np.int64, copy=False)
            t0_selected = t0_flat[two_hit]
            denom_selected = denom_flat[two_hit]

            out = slice(write_pos, write_pos + n_two)
            flat_index[out] = idx
            time_index[out] = start_selected
            target_time = origin + start_selected.astype(float) * dt
            weight[out] = (target_time - t0_selected) / denom_selected
            write_pos += n_two

            out = slice(write_pos, write_pos + n_two)
            flat_index[out] = idx
            time_index[out] = end_selected
            target_time = origin + end_selected.astype(float) * dt
            weight[out] = (target_time - t0_selected) / denom_selected
            write_pos += n_two

        # Segments with more grid indices
        wide_hit = valid_flat & (hit_count > 2)
        n_wide = int(np.count_nonzero(wide_hit))
        if n_wide:
            max_hits = int(np.max(hit_count[wide_hit]))
            for offset in range(max_hits):
                k = start_flat + offset
                mask = wide_hit & (k <= end_flat)
                n_mask = int(np.count_nonzero(mask))
                if not n_mask:
                    continue
                out = slice(write_pos, write_pos + n_mask)
                k_selected = k[mask].astype(np.int64, copy=False)
                flat_index[out] = flat_index_all[mask]
                time_index[out] = k_selected
                target_time = origin + k_selected.astype(float) * dt
                weight[out] = (target_time - t0_flat[mask]) / denom_flat[mask]
                write_pos += n_mask

        if write_pos != total_entries:
            flat_index = flat_index[:write_pos]
            time_index = time_index[:write_pos]
            weight = weight[:write_pos]
        weight = np.clip(weight, 0.0, 1.0)

        receiver_index = (flat_index // n_source).astype(np.int64)

        time_index_min = int(np.min(time_index))
        time_index_max = int(np.max(time_index))
        time_count = int(time_index_max - time_index_min + 1)
        time_offset = (time_index - time_index_min).astype(np.int64, copy=False)
        bin_index = time_offset * int(n_observers) + receiver_index

        occupied_counts = np.bincount(time_offset, minlength=time_count)
        occupied_time_offsets = np.flatnonzero(occupied_counts > 0).astype(np.int64)

        return RotatingStepPairDepositMap(
            n_observers=n_observers,
            flat_index=flat_index,
            weight=weight,
            bin_index=bin_index.astype(np.int64, copy=False),
            time_index_min=time_index_min,
            time_count=time_count,
            occupied_time_offsets=occupied_time_offsets,
        )

    def _apply_rotating_deposit_map_pair(
        self,
        *,
        deposit_map: RotatingStepPairDepositMap,
        previous_loading: Array,
        current_loading: Array,
        previous_thickness: Array | None = None,
        current_thickness: Array | None = None,
    ):
        """
        Sums the interpolated loading and thickness into bins of grid index and receiver.
        """

        previous_loading = np.asarray(previous_loading, dtype=float)
        current_loading = np.asarray(current_loading, dtype=float)
        if previous_loading.shape != current_loading.shape:
            raise ValueError("previous_loading and current_loading must have the same shape.")
        if previous_loading.ndim != 2:
            raise ValueError("rotating deposit map expects values with shape (n_observers, n_source).")
        if deposit_map.n_entries == 0:
            return {}, {}

        flat_idx = deposit_map.flat_index
        weight = deposit_map.weight
        one_minus_weight = 1.0 - weight
        n_bins = int(deposit_map.time_count) * int(deposit_map.n_observers)

        def deposits(previous: Array, current: Array):
            values = one_minus_weight * previous.ravel()[flat_idx] + weight * current.ravel()[flat_idx]
            reduced_flat = np.bincount(deposit_map.bin_index, weights=values, minlength=n_bins)
            reduced = reduced_flat.reshape(int(deposit_map.time_count), int(deposit_map.n_observers))
            return {
                int(deposit_map.time_index_min + int(offset)): reduced[int(offset)]
                for offset in deposit_map.occupied_time_offsets
            }

        loading_deposits = deposits(previous_loading, current_loading)

        if previous_thickness is None or current_thickness is None:
            return loading_deposits, {}

        previous_thickness = np.asarray(previous_thickness, dtype=float)
        current_thickness = np.asarray(current_thickness, dtype=float)
        if previous_thickness.shape != current_thickness.shape or previous_thickness.shape != previous_loading.shape:
            raise ValueError("thickness and loading arrays must have matching shape.")

        return loading_deposits, deposits(previous_thickness, current_thickness)

    def _fwh_common_factors(self, geometry: GeometryBatch, kin: dict[str, Array]):
        r_mag = _safe_distance(geometry.r_mag)
        r2 = r_mag * r_mag
        cos_theta = _cos_theta_with_unit_normals(geometry)
        mr = _rhat_dot(geometry, kin["mach"])
        one_minus_mr = _safe_one_minus_mr(mr)
        den2 = one_minus_mr * one_minus_mr
        den3 = den2 * one_minus_mr
        rhat_dot_mdot = _rhat_dot(geometry, kin["mach_dot"])

        return FwhCommonFactors(
            r_mag=r_mag,
            r2=r2,
            cos_theta=cos_theta,
            mr=mr,
            den2=den2,
            den3=den3,
            rhat_dot_mdot=rhat_dot_mdot,
            rhat_dot_normal_rotation=_rhat_dot(
                geometry,
                kin["normal_rotation"],
            ),
            area=geometry.source_area[None, :],
            mn=kin["normal_mach"][None, :],
            m2=kin["mach_squared"][None, :],
            vn=kin["normal_velocity"][None, :],
            vdotn=kin["normal_velocity_dot"][None, :],
        )

    def _loading_integrand_from_factors(self, factors: FwhCommonFactors, source_step: SourceStep):
        """
        Farassat 1A loading integrand with the rotation of the surface normals.
        """
        p = _source_row_from_size(source_step.p, factors.r_mag.shape[1])
        p_dot = _source_row_from_size(source_step.p_dot, factors.r_mag.shape[1])

        # Far field terms of p_dot and of the rotating normal
        term1 = (p_dot * factors.cos_theta) / (self.sound_speed * factors.r_mag * factors.den2)
        term1_rotation = (
            p * factors.rhat_dot_normal_rotation
        ) / (self.sound_speed * factors.r_mag * factors.den2)
        # Acceleration term
        term2 = (factors.rhat_dot_mdot * p * factors.cos_theta) / (self.sound_speed * factors.r_mag * factors.den3)
        # Near field terms
        term3 = p * (factors.cos_theta - factors.mn) / (factors.r2 * factors.den2)
        term4 = ((factors.mr - factors.m2) * p * factors.cos_theta) / (factors.r2 * factors.den3)
        return (term1 + term1_rotation + term2 + term3 + term4) * factors.area

    def _thickness_integrand_from_factors(self, factors: FwhCommonFactors):
        """
        Farassat 1A thickness integrand times the ambient density.
        """
        # vdotn is zero for a rigid rotation
        term1 = factors.vdotn / (factors.r_mag * factors.den2)
        term2 = (factors.vn * factors.rhat_dot_mdot) / (factors.r_mag * factors.den3)
        term3 = (self.sound_speed * factors.vn * (factors.mr - factors.m2)) / (factors.r2 * factors.den3)
        ambient_density = float(self.config.acoustic_parameters.density)
        return ambient_density * (term1 + term2 + term3) * factors.area


def _empty_rotating_deposit_map(n_observers: int):
    return RotatingStepPairDepositMap(
        n_observers=int(n_observers),
        flat_index=np.empty(0, dtype=np.int64),
        weight=np.empty(0, dtype=float),
        bin_index=np.empty(0, dtype=np.int64),
        time_index_min=0,
        time_count=0,
        occupied_time_offsets=np.empty(0, dtype=np.int64),
    )


def _format_bytes(nbytes: int):
    value = float(nbytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024.0


def _array_cache_fingerprint(values: Array) -> tuple[tuple[int, ...], str, bytes]:

    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(memoryview(array).cast("B"))
    return tuple(array.shape), array.dtype.str, digest.digest()


def _safe_distance(r_mag: Array):
    return np.maximum(np.asarray(r_mag, dtype=float), _EPS)


def _source_row_from_size(values: Array, n_source: int):
    values = np.asarray(values, dtype=float)
    n_source = int(n_source)
    if values.ndim != 1 or values.shape[0] != n_source:
        raise ValueError(f"source array must have shape ({n_source},), got {values.shape}.")
    return values[None, :]


def _unit_normals(source_normals: Array):
    normals = np.asarray(source_normals, dtype=float)
    norm = np.linalg.norm(normals, axis=1)
    if np.any(norm <= 0.0):
        raise ValueError("source normals must be non-zero.")
    return normals / norm[:, None]


def _cos_theta_with_unit_normals(geometry: GeometryBatch):
    normal_hat = _unit_normals(geometry.source_normals)
    return np.einsum("osj,sj->os", geometry.r_hat, normal_hat)


def _rhat_dot(geometry: GeometryBatch, source_vector: Array):
    return np.einsum("osj,sj->os", geometry.r_hat, np.asarray(source_vector, dtype=float))


def _safe_one_minus_mr(mr: Array):
    value = 1.0 - np.asarray(mr, dtype=float)
    if not np.all(np.isfinite(value)) or np.any(value <= 0.0):
        minimum = float(np.min(value))
        raise ValueError(
            "rotating FW-H 1-M_r must be finite and above 0, "
            f"got min(1-M_r)={minimum:.17g}"
        )
    minimum = float(np.min(value))
    if minimum < _MIN_ONE_MINUS_MR:
        raise ValueError(
            "rotating FW-H "
            f"min(1-M_r)={minimum:.17g} is below the margin "
            f"{_MIN_ONE_MINUS_MR:.17g}, which "
            f"amplifies the integrand by {1.0 / minimum**3:.3e}."
        )
    return value
