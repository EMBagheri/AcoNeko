"""
Interpolates the CFD volume sources onto the acoustic mesh, one acoustic step at a time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Iterator

import numpy as np

from .checks import (
    CHECK_LABELS,
    EPS_FACTOR,
    CheckResult,
    CrightonChecks,
    filtered_integral_check,
    mapping_check,
    zone_reconstruction_check,
)
from .data import (
    LIGHTHILL,
    LIGHTHILL_GRADIENT_VARIABLES,
    ONE_POINT,
    InterpolationConfig,
    ResamplingConfig,
    VolumeDynamicRecord,
    VolumeEndRecord,
    VolumeSourceAttributes,
    VolumeStaticData,
)
from .mesh import GENERATED_REGIONS, AcousticMesh, AcousticQuadrature, build_acoustic_quadrature, donor_to_cell_ownership
from .projection import (
    GalerkinResult,
    ProjectionResult,
    RetryableQuadratureError,
    assemble_galerkin_load,
    canonical_native_moments,
    conservative_correction,
)
from .resampling import (
    FirDesign,
    TemporalPassthrough,
    TemporalResampler,
    design_fir,
    resolve_passband_hz,
)
from .sampling import OnePointSampler, SpectralSampler
from .source_checks import VolumeSourceChecks
from .source_reader import VolumeSourceReader
from .windows import independently_damped_region_mask, native_window_data, target_window_data
from .writer import CfsSourceWriter


H_INTEGRAL_UNITS = "Pa*m^2"


@dataclass(frozen=True)
class InterpolatedStep:
    time: float
    nodal_load: np.ndarray
    h_load: np.ndarray | None
    quadrature_order: int
    native_sum: float
    moment_scale: float


@dataclass(frozen=True)
class _TargetResource:
    order: int
    quadrature: AcousticQuadrature
    zone_weights: np.ndarray
    independently_damped_regions: np.ndarray
    region_mask: np.ndarray
    active_mask: np.ndarray


@dataclass(frozen=True)
class _FilteredRecord:
    source: np.ndarray
    element_integral_source: np.ndarray
    lighthill_h: np.ndarray | None
    element_integral_h: np.ndarray | None
    source_gradient: np.ndarray | None
    h_gradients: tuple[np.ndarray, np.ndarray, np.ndarray] | None


class Interpolator:
    """
    A class to turn the source steps into nodal loads on the acoustic mesh.
    The source fields of each acoustic step are first filtered in time.
    Native moments of the CFD points are summed per acoustic cell and region.
    The source samples at the Gauss points are corrected to these moments and assembled into the nodal load.
    """

    def __init__(
        self,
        attributes: VolumeSourceAttributes,
        static: VolumeStaticData,
        mesh: AcousticMesh,
        config: InterpolationConfig,
        resampling: ResamplingConfig | None,
        fade_in_s: float,
        generated_mesh: bool = False,
    ):
        if attributes.source_kind != LIGHTHILL and config.h_integral_floor is not None:
            raise ValueError("interpolation.h_integral_floor applies to Lighthill sources only.")
        self.mesh = mesh
        self.config = config
        # Floor of the lighthill_h integrals, 1e-24 if the case file does not give it
        self.h_integral_floor = 1.0e-24 if config.h_integral_floor is None else config.h_integral_floor
        self.source_checks = VolumeSourceChecks(
            lighthill_source_integral_floor=config.source_integral_floor,
            lighthill_h_integral_floor=self.h_integral_floor,
        )
        self.setup = self.source_checks.validate_setup(attributes, static)
        self.source_units = f"{attributes.source_units}*m^3"
        self.fir: FirDesign | None = None
        if resampling is None:
            self.acoustic_dt = float(attributes.source_dt)
            self.resampler: TemporalResampler | TemporalPassthrough = TemporalPassthrough(
                attributes.source_dt,
                attributes.expected_dynamic_steps,
                attributes.time_origin,
                fade_in_duration=fade_in_s,
            )
        else:
            passband = resolve_passband_hz(
                source_dt=attributes.source_dt,
                acoustic_dt=resampling.acoustic_dt_s,
                highest_frequency_of_interest_hz=resampling.highest_frequency_of_interest_hz,
                acoustic_mesh_band_hz=resampling.acoustic_mesh_band_hz,
                producer_resolved_band_hz=resampling.producer_resolved_band_hz,
            )
            if passband is None:
                raise RuntimeError(
                    "[resampling] resampling needs at least one band when the acoustic time step does not decimate"
                )
            self.acoustic_dt = float(resampling.acoustic_dt_s)
            self.fir = design_fir(
                source_dt=attributes.source_dt,
                acoustic_dt=self.acoustic_dt,
                passband_hz=passband,
                transition_hz=resampling.transition_hz,
                attenuation_db=resampling.attenuation_db,
                fixed_dt_tolerance=attributes.fixed_dt_tolerance,
                max_denominator=resampling.max_rational_denominator,
            )
            self.resampler = TemporalResampler(
                self.fir,
                attributes.expected_dynamic_steps,
                attributes.time_origin,
                fade_in_duration=fade_in_s,
            )
        # Find the owner cells of each CFD point
        donor_points = np.column_stack((static.x.reshape(-1), static.y.reshape(-1), static.z.reshape(-1)))
        element_centres = np.column_stack(
            [np.mean(values.reshape(len(values), -1), axis=1) for values in (static.x, static.y, static.z)]
        )
        self.donor_ownership = donor_to_cell_ownership(
            mesh,
            donor_points,
            static.point_gid.reshape(-1),
            np.repeat(element_centres, static.x[0].size, axis=0),
        )
        _, self.native_zone_weights, native_region_values = native_window_data(static)
        self.native_independently_damped_regions = independently_damped_region_mask(
            native_region_values
        )
        # Mark the elements of each source region
        self.source_region_membership = np.zeros(
            (len(static.region_id), attributes.nel_global), dtype=bool
        )
        source_index = {int(gid): index for index, gid in enumerate(static.element_gid)}
        for region in range(len(static.region_id)):
            start = int(static.region_element_offsets[region])
            stop = int(static.region_element_offsets[region + 1])
            indices = [source_index[int(gid)] for gid in static.region_element_gid[start:stop]]
            self.source_region_membership[region, indices] = True
        self.resources = tuple(self._build_resource(order) for order in config.quadrature_orders)
        self._samplers: dict[int, SpectralSampler | OnePointSampler] = {}
        self.source_cells = np.zeros(mesh.n_cells, dtype=bool)
        for resource in self.resources:
            self.source_cells[resource.quadrature.cell_ids[resource.active_mask]] = True
        # Regions with loaded cells
        self.loaded_regions = [name for name, cells, _ in mesh.regions if np.any(self.source_cells[cells - 1])]
        if generated_mesh and self.loaded_regions != [GENERATED_REGIONS[0]]:
            raise ValueError(
                f"the windowed source reaches {self.loaded_regions}, enlarge source_min_m and "
                f"source_max_m to fit it in {GENERATED_REGIONS[0]}."
            )
        self._selected_index = 0
        self.crighton = (
            CrightonChecks(
                source_floor=config.source_integral_floor,
                source_units=self.source_units,
                h_floor=self.h_integral_floor,
                h_units=H_INTEGRAL_UNITS,
            )
            if attributes.source_kind == LIGHTHILL
            else None
        )
        self._source_mapping_scales: np.ndarray | None = None
        self._h_mapping_scales: np.ndarray | None = None
        self.maximum_normalized_residual: dict[str, float] = {}
        self.maximum_correction_ratio = 0.0

    @property
    def output_count(self) -> int:
        return int(self.resampler.schedule.output_count)

    @property
    def first_output_time(self) -> float:
        return float(self.resampler.schedule.first_output_time)

    @property
    def selected_quadrature_order(self) -> int:
        return int(self.resources[self._selected_index].order)

    def _build_resource(self, order: int) -> _TargetResource:
        """
        Quadrature and zone weights of one quadrature order.
        """
        quadrature = build_acoustic_quadrature(self.mesh, order)
        static = self.setup.static
        combined, zones, region_values = target_window_data(static, quadrature.points)
        active = region_values > 0.0
        overlapping = np.any(active & (np.sum(active, axis=0) > 1)[None, :], axis=1)
        independent = np.ascontiguousarray(np.any(active, axis=1) & ~overlapping, dtype=bool)
        return _TargetResource(order, quadrature, zones, independent, active, combined > 0.0)

    def _sampler(self, resource: _TargetResource) -> SpectralSampler | OnePointSampler:
        """
        Sampler of one quadrature order, built when the order is first used.
        """
        if resource.order not in self._samplers:
            static = self.setup.static
            if self.setup.attributes.resolved_element_type == ONE_POINT:
                self._samplers[resource.order] = OnePointSampler(
                    resource.quadrature.points,
                    static.x,
                    static.y,
                    static.z,
                    static.element_gid,
                    source_region_membership=self.source_region_membership,
                    target_region_mask=resource.region_mask,
                    active_mask=resource.active_mask,
                )
            else:
                self._samplers[resource.order] = SpectralSampler(
                    resource.quadrature.points,
                    static.x,
                    static.y,
                    static.z,
                    static.element_gid,
                    active_mask=resource.active_mask,
                )
        return self._samplers[resource.order]

    def _record(self, diagnostics: Iterable[CheckResult]) -> None:
        for item in diagnostics:
            previous = self.maximum_normalized_residual.get(item.check, 0.0)
            self.maximum_normalized_residual[item.check] = max(previous, float(item.normalized_residual))

    def _native_moments(self, values: np.ndarray) -> np.ndarray:
        static = self.setup.static
        return canonical_native_moments(
            self.donor_ownership,
            static.point_gid.reshape(-1),
            static.w_jacobian.reshape(-1),
            values.reshape(-1, *values.shape[4:]),
            self.native_zone_weights.reshape(len(static.region_id), -1),
            self.mesh.n_cells,
        )

    def _project(
        self,
        resource: _TargetResource,
        record: _FilteredRecord,
        source_native: np.ndarray,
        h_native: np.ndarray | None,
        time_value: float,
    ) -> tuple[np.ndarray, ProjectionResult, GalerkinResult, ProjectionResult | None, GalerkinResult | None]:
        fields = [record.source]
        if record.lighthill_h is not None:
            fields.extend(record.lighthill_h[..., component] for component in range(3))
        sampler = self._sampler(resource)
        if isinstance(sampler, OnePointSampler):
            gradients = None
            if record.source_gradient is not None:
                gradients = [record.source_gradient]
                if record.lighthill_h is not None:
                    if record.h_gradients is None:
                        raise RuntimeError(
                            "[sampling-gradients] Lighthill one_point reconstruction requires all h gradients"
                        )
                    gradients.extend(record.h_gradients)
            sampled = sampler.sample(fields, gradients=gradients)
        else:
            sampled = sampler.sample(fields, time=time_value)
        static = self.setup.static
        source_projection = conservative_correction(
            sampled[:, 0],
            resource.quadrature,
            resource.zone_weights,
            source_native,
            static.region_id,
            config=self.config,
        )
        source_galerkin = assemble_galerkin_load(
            self.mesh,
            resource.quadrature,
            source_projection.corrected,
            resource.zone_weights,
            source_native,
            source_projection.moment_scales,
            moment_floor=self.config.moment_floor,
        )
        h_projection = h_galerkin = None
        if record.lighthill_h is not None and h_native is not None:
            h_projection = conservative_correction(
                sampled[:, 1:4],
                resource.quadrature,
                resource.zone_weights,
                h_native,
                static.region_id,
                config=self.config,
            )
            h_galerkin = assemble_galerkin_load(
                self.mesh,
                resource.quadrature,
                h_projection.corrected,
                resource.zone_weights,
                h_native,
                h_projection.moment_scales,
                moment_floor=self.config.moment_floor,
            )
        return sampled, source_projection, source_galerkin, h_projection, h_galerkin

    @staticmethod
    def _freeze_scales(previous: np.ndarray | None, current: np.ndarray) -> np.ndarray:
        """
        Keeps the first nonzero scale of each entry.
        """
        values = np.ascontiguousarray(current, dtype=np.float64)
        if previous is None:
            return values.copy()
        fixed = np.asarray(previous, dtype=np.float64).copy()
        unset = fixed == 0.0
        fixed[unset & (values > 0.0)] = values[unset & (values > 0.0)]
        return fixed

    def _check_filtered_integrals(self, record: _FilteredRecord) -> None:
        static = self.setup.static
        weights = static.w_jacobian
        nel = weights.shape[0]
        self._record(
            filtered_integral_check(
                "source",
                (weights * record.source).reshape(nel, -1),
                record.element_integral_source,
                static.element_gid,
                physical_floor=self.config.source_integral_floor,
                units=self.source_units,
            )
        )
        if record.lighthill_h is not None and record.element_integral_h is not None:
            self._record(
                filtered_integral_check(
                    "lighthill_h",
                    (weights[..., None] * record.lighthill_h).reshape(nel, -1, 3),
                    record.element_integral_h,
                    static.element_gid,
                    physical_floor=self.h_integral_floor,
                    units=H_INTEGRAL_UNITS,
                )
            )

    def _interpolate(self, record: _FilteredRecord, time_value: float) -> InterpolatedStep:
        """
        Interpolates one filtered source step onto the acoustic mesh.
        """
        self._check_filtered_integrals(record)
        source_native = self._native_moments(record.source)
        h_native = None if record.lighthill_h is None else self._native_moments(record.lighthill_h)

        result = None
        last_retry: RetryableQuadratureError | None = None
        # Higher quadrature order on a failed projection
        for index in range(self._selected_index, len(self.resources)):
            try:
                result = self._project(
                    self.resources[index], record, source_native, h_native, time_value
                )
            except RetryableQuadratureError as exc:
                last_retry = exc
                continue
            self._selected_index = index
            break
        if result is None:
            raise RuntimeError(
                f"[quadrature-retry-exhausted] orders={self.config.quadrature_orders} final={last_retry}"
            )
        selected = self.resources[self._selected_index]
        _, source_projection, source_galerkin, h_projection, h_galerkin = result
        static = self.setup.static
        self.maximum_correction_ratio = max(
            self.maximum_correction_ratio, source_projection.maximum_correction_ratio
        )

        # Moment check of each cell and region
        source_scales = source_projection.moment_scales
        self._source_mapping_scales = self._freeze_scales(self._source_mapping_scales, source_scales)
        self._record(
            mapping_check(
                source_projection.corrected_moments,
                source_projection.native_moments,
                static.region_id,
                physical_floor=self.config.source_integral_floor,
                units=self.source_units,
                contribution_scales=source_scales,
                characteristic_scales=self._source_mapping_scales,
            )
        )
        if h_projection is not None:
            self.maximum_correction_ratio = max(
                self.maximum_correction_ratio, h_projection.maximum_correction_ratio
            )
            h_scales = h_projection.moment_scales
            self._h_mapping_scales = self._freeze_scales(self._h_mapping_scales, h_scales)
            self._record(
                mapping_check(
                    h_projection.corrected_moments,
                    h_projection.native_moments,
                    static.region_id,
                    physical_floor=self.h_integral_floor,
                    units=H_INTEGRAL_UNITS,
                    contribution_scales=h_scales,
                    characteristic_scales=self._h_mapping_scales,
                )
            )
        self._record(
            (
                zone_reconstruction_check(
                    source_galerkin.zone_global_loads,
                    source_galerkin.global_load,
                    physical_floor=self.config.source_integral_floor,
                    units=self.source_units,
                ),
            )
        )
        if self.crighton is not None and record.lighthill_h is not None:
            assert h_galerkin is not None and h_projection is not None
            self._record(
                (
                    zone_reconstruction_check(
                        h_galerkin.zone_global_loads,
                        h_galerkin.global_load,
                        physical_floor=self.h_integral_floor,
                        units=H_INTEGRAL_UNITS,
                    ),
                )
            )
            # Regions without overlap at the CFD and the Gauss points
            independently_damped = (
                self.native_independently_damped_regions & selected.independently_damped_regions
            )
            independent_ids = static.region_id[independently_damped]
            any_independent = bool(np.any(independently_damped))
            self._record(
                self.crighton.evaluate(
                    static.w_jacobian * record.source,
                    static.w_jacobian[..., None] * record.lighthill_h,
                    region_weights=(
                        self.native_zone_weights[independently_damped] if any_independent else None
                    ),
                    region_ids=independent_ids,
                    prefix="native",
                )
            )
            weights = selected.quadrature.weights
            self._record(
                self.crighton.evaluate(
                    weights * np.asarray(source_projection.corrected),
                    weights[:, None] * np.asarray(h_projection.corrected),
                    region_weights=(
                        selected.zone_weights[independently_damped] if any_independent else None
                    ),
                    region_ids=independent_ids,
                    prefix="mapped",
                )
            )
        return InterpolatedStep(
            time_value,
            np.asarray(source_galerkin.global_load),
            None if h_galerkin is None else np.asarray(h_galerkin.global_load),
            selected.order,
            float(np.sum(source_native)),
            float(np.sum(source_projection.moment_scales)),
        )

    def _filter(
        self,
        delay: tuple[VolumeDynamicRecord, ...],
        *,
        window_start: int,
        output_position: int,
    ) -> _FilteredRecord:
        """
        Filters every source field of the delay line for one acoustic step.
        """
        def filtered(name: str) -> np.ndarray:
            window = np.stack([getattr(item, name) for item in delay], axis=0)
            return self.resampler.filter_window(
                window, window_start=window_start, output_position=output_position
            )

        lighthill = self.setup.attributes.source_kind == LIGHTHILL
        gradients = delay[0].source_gradient is not None
        return _FilteredRecord(
            source=filtered("source"),
            element_integral_source=filtered("element_integral_source"),
            lighthill_h=filtered("lighthill_h") if lighthill else None,
            element_integral_h=filtered("element_integral_h") if lighthill else None,
            source_gradient=filtered("source_gradient") if gradients else None,
            h_gradients=(
                tuple(filtered(name) for name in LIGHTHILL_GRADIENT_VARIABLES)
                if gradients and lighthill
                else None
            ),
        )

    def run(
        self, records: Iterable[VolumeDynamicRecord | VolumeEndRecord]
    ) -> Iterator[InterpolatedStep]:
        """
        Yields the nodal load of each acoustic step once the dynamic steps of its FIR support are read.
        Only the source steps of one FIR support are kept in memory.
        """

        delay_length = self.resampler.delay_length
        delay: deque[VolumeDynamicRecord] = deque()
        position = 0
        end_seen = False
        for item in records:
            if isinstance(item, VolumeEndRecord):
                self.source_checks.validate_end(item.header, item.present_variables)
                end_seen = True
                continue
            if end_seen:
                raise RuntimeError("[record-after-end] a dynamic record follows the END record")
            self.source_checks.validate_dynamic(item)
            current = int(item.header.sequence_index)
            if len(delay) == delay_length:
                delay.popleft()
            delay.append(item)
            # Interpolate every output whose FIR support is read
            while (
                position < self.output_count
                and self.resampler.ready_input_index(position) <= current
            ):
                if len(delay) != delay_length:
                    raise RuntimeError("[fir-support] an acoustic output became ready before the delay line was full")
                filtered = self._filter(
                    tuple(delay), window_start=current - delay_length + 1, output_position=position
                )
                output_time = float(self.resampler.schedule.output_times[position])
                yield self._interpolate(filtered, output_time)
                position += 1
        self.source_checks.finish()
        if not end_seen:
            raise RuntimeError("[missing-end] the records end without the END record")
        if position != self.output_count:
            raise RuntimeError(f"[fir-support] produced {position} acoustic steps, expected {self.output_count}")


class InterpolationProcessor:
    """
    A class to interpolate every step of the source reader and write it with the writer.
    """

    def __init__(self, source_reader: VolumeSourceReader, interpolator: Interpolator, writer: CfsSourceWriter):
        self.source_reader = source_reader
        self.interpolator = interpolator
        self.writer = writer

    def run(self) -> None:

        interpolator = self.interpolator
        with self.source_reader:
            try:
                for step in interpolator.run(self.source_reader.records()):
                    self.writer.add(
                        step.time,
                        step.nodal_load,
                        order=step.quadrature_order,
                        native_sum=step.native_sum,
                        moment_scale=step.moment_scale,
                        h_load=step.h_load,
                    )
                self.writer.close()
                # Reread the written file
                check = self.writer.verify()
            except BaseException:
                self.writer.abort()
                raise
        loaded = interpolator.loaded_regions
        print(
            f"wrote {self.writer.path}: {check['steps']} steps, largest relative nodal-sum residual "
            f"{check['max_relative_nodal_sum_residual']:.3g}, loads on the regions {loaded}"
        )
        if len(loaded) > 1:
            print("note: OpenCFS adds the rhsValues of regions that share nodes")
        print(
            f"quadrature order {interpolator.selected_quadrature_order}, "
            f"largest correction ratio {interpolator.maximum_correction_ratio:.3g}"
        )
        print(f"largest relative error of each check, limit {EPS_FACTOR:.3g}:")
        for name, label in CHECK_LABELS.items():
            if name in interpolator.maximum_normalized_residual:
                print(f"  {label}: {interpolator.maximum_normalized_residual[name]:.3g}")
