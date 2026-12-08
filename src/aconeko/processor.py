"""
Processing of the source timesteps into the pressure signals of the receivers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .data import (
    AcousticBlock,
    AconekoConfig,
    PropagationBounds,
    ReceiverSet,
    SourceGeometry,
    SourceLayout,
    SourceStep,
    SourceStepPair,
    SurfaceSet,
)
from .receivers import observer_batch_slices
from .writers import move_outputs_into_place


Array = np.ndarray
PendingKey = tuple[int, int, int]


@dataclass(frozen=True)
class _SurfacePartition:
    surface_id: int | None
    geometry: SourceGeometry
    local_mask: Array | None
    source_slice: slice
    writer: object | None
    pending: dict[PendingKey, AcousticBlock]


def _surface_output_file(output_file, surface_id: int):
    path = Path(output_file)
    return path.with_name(f"{path.stem}_surface_{int(surface_id)}{path.suffix}")


@dataclass
class AcousticStreamingProcessor:
    """
    A class to compute the pressure signals of the receivers from the source timesteps of HDF5 files or an ADIOS2 stream.
    """

    config: AconekoConfig
    source_reader: object
    source_reader_factory: object | None
    receiver_provider: object
    geometry_model: object
    temporal_scheme: object
    acoustic_analogy: object
    writer: object
    mpi_context: object
    progress_reporter: object
    profiler: object

    def __post_init__(self):
        self.output_files = [Path(self.config.output.output_file)]
        self._last_time_complete = None

    def run(self):
        success = False
        try:
            with self.profiler.section("preprocessing.run_if_needed"):
                self._apply_preprocessing_if_needed()
            with self.profiler.section("source_reader.open"):
                self.source_reader.open()

            with self.profiler.section("source_reader.get_global_source_size"):
                global_source_size = int(self.source_reader.get_global_source_size())
            with self.profiler.section("mpi.split_source_range"):
                source_layout = self._source_layout_for_decomposition(global_source_size)
            with self.profiler.section("source_reader.read_static_geometry"):
                source_geometry = self.source_reader.read_static_geometry(source_layout)
            source_geometry = self.acoustic_analogy.oriented_geometry(source_geometry)
            with self.profiler.section("receiver_provider.get_receivers"):
                receivers = self.receiver_provider.get_receivers()
            self._print_run_recommendations(global_source_size, receivers)

            # Propagation delay bounds over all ranks
            with self.profiler.section("geometry.compute_local_bounds"):
                local_bounds = self._local_bounds_for_decomposition(source_geometry, receivers)
            with self.profiler.section("mpi.allreduce_bounds"):
                global_bounds = self.mpi_context.allreduce_bounds(local_bounds)

            if self.config.source.mode == "hdf5_batch":
                with self.profiler.section("processor.run_hdf5_total"):
                    self._run_hdf5(source_layout, source_geometry, receivers, global_bounds)
            elif self.config.source.mode == "adios2_stream":
                with self.profiler.section("processor.run_adios2_total"):
                    self._run_steps(source_layout, source_geometry, receivers, global_bounds)
            else:
                raise ValueError(f"Unsupported source mode: {self.config.source.mode}")
            success = True
        finally:
            with self.profiler.section("source_reader.close"):
                self.source_reader.close()
            if success:
                self.profiler.print_report(self.mpi_context, print_rank=self.config.display.print_rank)

    def _apply_preprocessing_if_needed(self):
        """
        Runs the filter and the time interpolation of the HDF5 source data if enabled.
        """

        if self.config.source.mode != "hdf5_batch" or self.config.source.hdf5 is None:
            return

        hdf5_cfg = self.config.source.hdf5
        needs_preprocessing = hdf5_cfg.filter.enabled or hdf5_cfg.time_interpolation.enabled
        if not needs_preprocessing:
            return

        from .preprocessing import Hdf5Preprocessor

        effective_config = Hdf5Preprocessor(self.config, self.mpi_context).run_if_needed()
        if effective_config == self.config:
            return

        if self.source_reader_factory is None:
            raise RuntimeError("Cannot rebuild source reader after HDF5 preprocessing.")

        self.config = effective_config
        self.source_reader = self.source_reader_factory(effective_config)


    def _uses_receiver_decomposition(self):
        return self.config.parallel.decomposition == "receiver"

    def _source_layout_for_decomposition(self, global_source_size: int):
        if self._uses_receiver_decomposition():
            return SourceLayout(global_size=int(global_source_size), local_start=0, local_count=int(global_source_size))
        return self.mpi_context.split_source_range(global_source_size)

    def _receiver_owned_slice(self, receivers: ReceiverSet):
        start, count = self.mpi_context.split_receiver_range(receivers.count)
        return slice(start, start + count)

    def _owned_observer_slices(self, receivers: ReceiverSet):
        if not self._uses_receiver_decomposition():
            return observer_batch_slices(receivers.count, self.config.streaming.observer_batch_size)

        owned = self._receiver_owned_slice(receivers)
        batch_size = self.config.streaming.observer_batch_size
        if batch_size is None:
            return [owned]

        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("streaming.observer_batch_size must be positive when set.")
        return [slice(start, min(start + batch_size, owned.stop)) for start in range(owned.start, owned.stop, batch_size)]

    def _output_observer_slices(self, receivers: ReceiverSet):

        observer_slices = list(self._owned_observer_slices(receivers))
        if not observer_slices and self._uses_receiver_decomposition() and self.writer.writes_on_all_ranks:
            return [self._receiver_owned_slice(receivers)]
        return observer_slices

    def _local_bounds_for_decomposition(self, source_geometry, receivers: ReceiverSet):
        if not self._uses_receiver_decomposition():
            return self.geometry_model.compute_local_bounds(source_geometry, receivers)

        receiver_slice = self._receiver_owned_slice(receivers)
        local_receivers = ReceiverSet(points=receivers.points[receiver_slice], topology=None)
        local_bounds = self.geometry_model.compute_local_bounds(source_geometry, local_receivers)
        return PropagationBounds(
            t_min_delay=float(local_bounds.t_min_delay),
            t_max_delay=float(local_bounds.t_max_delay),
        )

    def _print_run_recommendations(self, global_source_size: int, receivers: ReceiverSet):
        if not self.mpi_context.should_print(self.config.display.print_rank):
            return

        n_source = max(1, int(global_source_size))
        n_receivers = int(receivers.count)
        ratio = float(n_receivers) / float(n_source)

        if self.writer.writes_on_all_ranks:
            if ratio >= 10.0 and self.config.parallel.decomposition != "receiver":
                print(
                    "[aconeko] INFO: "
                    f"N_receivers/N_source={ratio:.2f} ({n_receivers}/{n_source}). "
                    "Receiver decomposition may scale better for this case.",
                    flush=True,
                )
            elif ratio <= 0.1 and self.config.parallel.decomposition != "source":
                print(
                    "[aconeko] INFO: "
                    f"N_source/N_receivers={1.0 / max(ratio, 1.0e-300):.2f} ({n_source}/{n_receivers}). "
                    "Source decomposition may scale better for this case.",
                    flush=True,
                )

        observer_slices = self._owned_observer_slices(receivers)
        if observer_slices:
            self.acoustic_analogy.print_memory_estimate(
                max(int(s.stop) - int(s.start) for s in observer_slices),
                n_source,
                int(self._source_layout_for_decomposition(n_source).local_count),
            )


    def _run_hdf5(self, source_layout, source_geometry, receivers: ReceiverSet, global_bounds):
        """
        Reads the HDF5 source steps in pairs and deposits them on the output time grid.
        """

        with self.profiler.section("source_reader.configure_observer_time_window"):
            self.source_reader.configure_observer_time_window(global_bounds)

        with self.profiler.section("source_reader.iter_step_handles"):
            handles = list(self.source_reader.iter_step_handles())
        if len(handles) < 2:
            raise ValueError("At least two HDF5 source steps are required.")

        output_handles = self.source_reader.output_step_handles()
        output_handles = handles if output_handles is None else list(output_handles)
        if len(output_handles) < 2:
            raise ValueError("At least two HDF5 output timesteps are required.")

        with self.profiler.section("temporal_scheme.initialize_from_read_and_output_steps"):
            self.temporal_scheme.initialize_from_read_and_output_steps(handles, output_handles, global_bounds)
        time_values = self.temporal_scheme.output_times_for_tau()
        time_complete = self.source_reader.time_complete()
        if time_complete is None and len(time_values) > 0:
            time_complete = (float(time_values[0]), float(time_values[-1]))
        self._last_time_complete = time_complete

        self._run_steps(source_layout, source_geometry, receivers, global_bounds, handles, time_values, time_complete)

    def _run_steps(
        self,
        source_layout,
        source_geometry,
        receivers: ReceiverSet,
        global_bounds,
        handles=None,
        time_values=None,
        time_complete=None,
    ):
        """
        Reads one source step at a time and deposits previous_step and current_step on every partition.
        """

        partitions = self._surface_partitions(source_layout, source_geometry)
        writers: list[object] = []
        try:
            for partition in partitions:
                if partition.writer is not None:
                    with self.profiler.section("writer.open"):
                        partition.writer.open(receivers, time_values=time_values, time_complete=time_complete)
                    writers.append(partition.writer)
        except BaseException:
            self._finish_writers(writers, success=False)
            raise

        previous_step: SourceStep | None = None
        first_source_time = None
        next_flush_index = 0
        pair_count = 0
        step_count = 0
        writer_success = False
        try:
            for handle in handles or self.source_reader.iter_step_handles():
                step_count += 1
                with self.profiler.section("source_reader.read_step"):
                    current_step = self.source_reader.read_step(handle, source_layout)
                if handles is None:
                    self._progress_stream(
                        f"received write_step={handle.write_step}, t={handle.time:.6e}, dt={handle.dt:.6e}",
                        "step-received",
                        handle.write_step + 1,
                    )
                if previous_step is None:
                    first_source_time = float(current_step.time)
                    previous_step = current_step
                    continue

                if self.temporal_scheme.bounds is None:
                    with self.profiler.section("temporal_scheme.initialize_streaming"):
                        self.temporal_scheme.initialize_streaming(previous_step, current_step, global_bounds)
                else:
                    with self.profiler.section("temporal_scheme.validate_step_pair"):
                        self.temporal_scheme.validate_step_pair(previous_step.time, current_step.time)
                for partition in partitions:
                    self._deposit_step_pair(partition, receivers, previous_step, current_step, next_flush_index)

                # Flush the output times that later source steps cannot reach
                with self.profiler.section("temporal_scheme.ready_output_index_stop"):
                    ready_stop_candidate = self.temporal_scheme.ready_output_index_stop(current_step.time)
                flush_stop = self._ready_flush_stop(next_flush_index, max(next_flush_index, ready_stop_candidate))
                if flush_stop > next_flush_index:
                    if handles is None:
                        self._set_time_complete(writers, first_source_time, current_step.time, flush_stop - 1, global_bounds)
                    for partition in partitions:
                        self._flush_deposited_indices(partition, receivers, range(next_flush_index, flush_stop))
                    next_flush_index = flush_stop

                previous_step = current_step
                pair_count += 1
                if handles is None:
                    self._progress_stream(
                        f"processed source_pair={pair_count}, flushed_output_before={next_flush_index}",
                        "source-pair-processed",
                        pair_count,
                    )
                else:
                    self._progress_offline(pair_count, len(handles) - 1, f"timestep {handle.step_index}")

            if handles is None and step_count < 2:
                raise RuntimeError(
                    "Source stream ended after "
                    f"{step_count} dynamic timestep(s), at least two "
                    "are required."
                )

            # Flush the remaining output times on all ranks
            final_stop = next_flush_index if time_values is None else max(next_flush_index, len(time_values))
            for partition in partitions:
                if partition.pending:
                    final_stop = max(final_stop, max(key[0] for key in partition.pending) + 1)
            if self.mpi_context.is_mpi:
                final_stop = int(max(self.mpi_context.allgather(final_stop)))
            if final_stop > next_flush_index:
                for partition in partitions:
                    self._flush_deposited_indices(partition, receivers, range(next_flush_index, final_stop))
            if handles is None:
                self._progress_stream(f"final flush output_before={final_stop}", "output-flushed", final_stop)
                self._set_time_complete(writers, first_source_time, previous_step.time, final_stop - 1, global_bounds)
            writer_success = True
        finally:
            if writers:
                with self.profiler.section("writer.close"):
                    self._finish_writers(writers, success=writer_success)

    def _surface_partitions(self, source_layout: SourceLayout, source_geometry: SourceGeometry):
        """
        Returns the partitions of the local source points, one per surface if the analogy sets separate_surfaces.
        """

        writes = self.writer.writes_on_all_ranks or self.mpi_context.is_root
        surface_set = source_geometry.surface_set
        if not self.acoustic_analogy.separate_surfaces or surface_set is None or len(surface_set.surfaces) == 1:
            return [
                _SurfacePartition(
                    surface_id=None,
                    geometry=source_geometry,
                    local_mask=None,
                    source_slice=source_geometry.source_slice,
                    writer=self.writer if writes else None,
                    pending={},
                )
            ]

        if source_geometry.surface_ids is None:
            raise RuntimeError(
                "Multi-surface permeable FW-H streaming requires "
                "SourceGeometry.surface_ids."
            )
        local_surface_ids = np.asarray(source_geometry.surface_ids)
        if local_surface_ids.shape != (source_geometry.points.shape[0],):
            raise ValueError(
                "SourceGeometry.surface_ids must have shape (n_local,), got "
                f"{local_surface_ids.shape}."
            )

        output_file = self.config.output.output_file
        self.output_files = [
            _surface_output_file(output_file, surface_id)
            for surface_id in sorted(surface.surface_id for surface in surface_set.surfaces)
        ]
        partitions: list[_SurfacePartition] = []
        for surface_index, surface in enumerate(surface_set.surfaces):
            local_mask = local_surface_ids == surface.surface_id
            global_start, global_stop = surface_set.point_range(surface_index)
            intersection_start = max(source_layout.local_start, global_start)
            intersection_stop = min(source_layout.local_stop, global_stop)
            local_start = max(0, intersection_start - global_start)
            local_stop = max(local_start, intersection_stop - global_start)
            surface_slice = slice(local_start, local_stop)
            single_surface_set = SurfaceSet(
                surfaces=(surface,),
                surface_offsets=(0, surface.point_count),
            )
            partitions.append(
                _SurfacePartition(
                    surface_id=surface.surface_id,
                    geometry=SourceGeometry(
                        points=np.asarray(source_geometry.points)[local_mask],
                        normals=np.asarray(source_geometry.normals)[local_mask],
                        area=np.asarray(source_geometry.area)[local_mask],
                        global_size=surface.point_count,
                        source_slice=surface_slice,
                        surface_set=single_surface_set,
                        surface_ids=local_surface_ids[local_mask],
                    ),
                    local_mask=local_mask,
                    source_slice=surface_slice,
                    writer=self.writer.for_output_file(_surface_output_file(output_file, surface.surface_id)) if writes else None,
                    pending={},
                )
            )
        return partitions

    def _surface_step(self, step: SourceStep, partition: _SurfacePartition):
        if partition.local_mask is None:
            return step

        mask = partition.local_mask

        def masked(values):
            if values is None:
                return None
            return np.asarray(values)[mask]

        metadata = None if step.metadata is None else dict(step.metadata)
        if metadata is not None and partition.surface_id is not None:
            metadata["surface_id"] = partition.surface_id
        return SourceStep(
            step_index=step.step_index,
            write_step=step.write_step,
            time=step.time,
            dt=step.dt,
            p=masked(step.p),
            p_dot=masked(step.p_dot),
            source_slice=partition.source_slice,
            metadata=metadata,
            u=masked(step.u),
            u_dot=masked(step.u_dot),
            rho=masked(step.rho),
            rho_dot=masked(step.rho_dot),
        )

    def _deposit_step_pair(
        self,
        partition: _SurfacePartition,
        receivers: ReceiverSet,
        previous_step: SourceStep,
        current_step: SourceStep,
        output_index_min: int,
    ):
        step_pair = SourceStepPair(
            previous=self._surface_step(previous_step, partition),
            current=self._surface_step(current_step, partition),
        )
        for observer_slice in self._owned_observer_slices(receivers):
            receiver_points = receivers.points[observer_slice]
            with self.profiler.section("acoustic_analogy.compute_deposited_partials"):
                local_blocks = self.acoustic_analogy.compute_deposited_partials(
                    source_geometry=partition.geometry,
                    step_pair=step_pair,
                    receiver_points=receiver_points,
                    observer_slice=observer_slice,
                    geometry_model=self.geometry_model,
                    temporal_scheme=self.temporal_scheme,
                    output_index_min=output_index_min,
                )
            with self.profiler.section("processor.add_pending_blocks"):
                for block in local_blocks:
                    self._add_pending_block(partition.pending, block)

    def _add_pending_block(self, pending: dict[PendingKey, AcousticBlock], block: AcousticBlock):
        receiver_slice = self._normalized_observer_slice(block.observer_slice)
        key = (int(block.time_index), receiver_slice.start, receiver_slice.stop)
        if key not in pending:
            pending[key] = AcousticBlock(
                time_index=int(block.time_index),
                time_value=float(block.time_value),
                observer_slice=receiver_slice,
                p_acou=np.asarray(block.p_acou, dtype=float).copy(),
                p_loading=None if block.p_loading is None else np.asarray(block.p_loading, dtype=float).copy(),
                p_thickness=None if block.p_thickness is None else np.asarray(block.p_thickness, dtype=float).copy(),
            )
            return

        stored = pending[key]
        stored.p_acou += np.asarray(block.p_acou, dtype=float)
        if block.p_loading is not None:
            if stored.p_loading is None:
                stored.p_loading = np.zeros_like(stored.p_acou)
            stored.p_loading += np.asarray(block.p_loading, dtype=float)
        if block.p_thickness is not None:
            if stored.p_thickness is None:
                stored.p_thickness = np.zeros_like(stored.p_acou)
            stored.p_thickness += np.asarray(block.p_thickness, dtype=float)

    def _uses_batched_parallel_flush(self):
        return self.writer.writes_on_all_ranks and self.config.output.update.reduction_block_size > 1

    def _ready_flush_stop(self, next_flush_index: int, ready_stop: int):
        block_size = int(self.config.streaming.timestep_batch_size)
        if self._uses_batched_parallel_flush():
            block_size = math.lcm(
                block_size,
                int(self.config.output.update.reduction_block_size),
            )
        ready_count = int(ready_stop) - int(next_flush_index)
        if ready_count < block_size:
            return int(next_flush_index)
        return int(next_flush_index) + (ready_count // block_size) * block_size

    def _flush_deposited_indices(self, partition: _SurfacePartition, receivers: ReceiverSet, time_indices):
        if self._uses_batched_parallel_flush():
            self._flush_deposited_indices_batched(partition, receivers, time_indices)
            return

        observer_slices = self._output_observer_slices(receivers)
        for time_index in time_indices:
            with self.profiler.section("temporal_scheme.output_time_for_index"):
                time_value = self.temporal_scheme.output_time_for_index(int(time_index))
            reduced_blocks = []
            for observer_slice in observer_slices:
                receiver_slice = self._normalized_observer_slice(observer_slice)
                key = (int(time_index), receiver_slice.start, receiver_slice.stop)
                block = partition.pending.pop(key, None)
                if block is None:
                    with self.profiler.section("processor.zero_block"):
                        block = self._zero_block(time_index=int(time_index), time_value=time_value, receiver_slice=receiver_slice)
                with self.profiler.section("processor.reduce_block"):
                    reduced_block = self._reduce_block(block)
                if partition.writer is not None and reduced_block is not None:
                    reduced_blocks.append(reduced_block)
            if partition.writer is not None and reduced_blocks:
                with self.profiler.section("writer.write_block"):
                    partition.writer.write_blocks(reduced_blocks)

    def _flush_deposited_indices_batched(self, partition: _SurfacePartition, receivers: ReceiverSet, time_indices):
        time_indices = list(time_indices)
        block_size = int(self.config.output.update.reduction_block_size)
        observer_slices = self._output_observer_slices(receivers)

        for start in range(0, len(time_indices), block_size):
            output_blocks = []
            block_indices = time_indices[start:start + block_size]
            for observer_slice in observer_slices:
                receiver_slice = self._normalized_observer_slice(observer_slice)
                receiver_count = receiver_slice.stop - receiver_slice.start
                local_values = np.zeros((len(block_indices), receiver_count), dtype=float)
                block_times = []

                for row, time_index in enumerate(block_indices):
                    with self.profiler.section("temporal_scheme.output_time_for_index"):
                        time_value = self.temporal_scheme.output_time_for_index(int(time_index))
                    block_times.append(float(time_value))
                    key = (int(time_index), receiver_slice.start, receiver_slice.stop)
                    block = partition.pending.pop(key, None)
                    if block is None:
                        continue
                    values = np.asarray(block.p_acou, dtype=float)
                    if values.shape[0] != receiver_count:
                        raise ValueError("p_acou length does not match observer slice length.")
                    local_values[row, :] = values

                with self.profiler.section("processor.reduce_block"):
                    if self._uses_receiver_decomposition():
                        reduced_values = local_values
                    else:
                        with self.profiler.section("mpi.allreduce_sum.p_acou"):
                            reduced_values = self.mpi_context.allreduce_sum(local_values)

                if partition.writer is not None:
                    output_blocks.extend(
                        [
                        AcousticBlock(
                            time_index=int(time_index),
                            time_value=block_times[row],
                            observer_slice=receiver_slice,
                            p_acou=np.asarray(reduced_values[row], dtype=float),
                        )
                        for row, time_index in enumerate(block_indices)
                        ]
                    )
            if partition.writer is not None and output_blocks:
                with self.profiler.section("writer.write_block"):
                    partition.writer.write_blocks(output_blocks)

    def _zero_block(self, *, time_index: int, time_value: float, receiver_slice: slice):
        count = receiver_slice.stop - receiver_slice.start
        zeros = np.zeros(count, dtype=float)
        return AcousticBlock(
            time_index=int(time_index),
            time_value=float(time_value),
            observer_slice=receiver_slice,
            p_acou=zeros.copy(),
            p_loading=zeros.copy(),
            p_thickness=zeros.copy(),
        )

    @staticmethod
    def _normalized_observer_slice(observer_slice: slice):
        start = 0 if observer_slice.start is None else int(observer_slice.start)
        stop = int(observer_slice.stop)
        return slice(start, stop)

    def _reduce_block(self, block: AcousticBlock):
        if self.writer.writes_on_all_ranks:
            if self._uses_receiver_decomposition():
                return block
            with self.profiler.section("mpi.allreduce_sum.p_acou"):
                p_acou = self.mpi_context.allreduce_sum(block.p_acou)
            return AcousticBlock(
                time_index=block.time_index,
                time_value=block.time_value,
                observer_slice=block.observer_slice,
                p_acou=p_acou,
            )

        with self.profiler.section("mpi.reduce_sum.p_acou"):
            p_acou = self.mpi_context.reduce_sum(block.p_acou, root=0)

        p_loading = None
        p_thickness = None
        if self.writer.stores_noise_terms:
            local_loading = block.p_loading if block.p_loading is not None else block.p_acou
            local_thickness = block.p_thickness if block.p_thickness is not None else np.zeros_like(block.p_acou)
            with self.profiler.section("mpi.reduce_sum.p_loading"):
                p_loading = self.mpi_context.reduce_sum(local_loading, root=0)
            with self.profiler.section("mpi.reduce_sum.p_thickness"):
                p_thickness = self.mpi_context.reduce_sum(local_thickness, root=0)

        if not self.mpi_context.is_root:
            return None

        return AcousticBlock(
            time_index=block.time_index,
            time_value=block.time_value,
            observer_slice=block.observer_slice,
            p_acou=p_acou,
            p_loading=p_loading,
            p_thickness=p_thickness,
        )

    def _set_time_complete(
        self,
        writers: list[object],
        first_source_time: float,
        last_source_time: float,
        last_output_index: int,
        global_bounds: PropagationBounds,
    ):
        """
        Sets time_complete in the writers for the output times up to last_output_index.
        """

        if not writers:
            return
        if last_output_index < 0 or self.temporal_scheme.dt_effective is None:
            time_complete = (float("nan"), float("nan"))
        else:
            first_output_time = self.temporal_scheme.output_time_for_index(0)
            last_output_time = self.temporal_scheme.output_time_for_index(int(last_output_index))
            if global_bounds.receiver_min_delay is not None and global_bounds.receiver_max_delay is not None:
                receiver_min = np.asarray(global_bounds.receiver_min_delay, dtype=float)
                receiver_max = np.asarray(global_bounds.receiver_max_delay, dtype=float)
                complete_start = np.maximum(float(first_output_time), float(first_source_time) + receiver_max)
                complete_end = np.minimum(float(last_output_time), float(last_source_time) + receiver_min)
                time_complete = np.column_stack((complete_start, complete_end))
                invalid = time_complete[:, 0] > time_complete[:, 1]
                time_complete[invalid, :] = np.nan
            else:
                complete_start = max(float(first_output_time), float(first_source_time) + float(global_bounds.t_max_delay))
                complete_end = min(float(last_output_time), float(last_source_time) + float(global_bounds.t_min_delay))
                if complete_start <= complete_end:
                    time_complete = (float(complete_start), float(complete_end))
                else:
                    time_complete = (float("nan"), float("nan"))

        self._last_time_complete = time_complete
        for writer in writers:
            with self.profiler.section("writer.set_time_complete"):
                writer.set_time_complete(time_complete)

    def _with_time_complete(self, message: str):
        if self._last_time_complete is None:
            return f"{message} | time_complete=[nan, nan]"
        arr = np.asarray(self._last_time_complete, dtype=float).reshape(-1)
        if arr.size < 2 or not np.all(np.isfinite(arr[:2])):
            return f"{message} | time_complete=[nan, nan]"
        return f"{message} | time_complete=[{arr[0]:.6e}, {arr[1]:.6e}]"

    @staticmethod
    def _finish_writers(writers, *, success: bool):

        writers = list(writers)
        if not success:
            for writer in reversed(writers):
                writer.abort()
            return

        try:
            for writer in writers:
                writer.prepare()
            move_outputs_into_place(writers)
        except BaseException:
            for writer in reversed(writers):
                writer.abort()
            raise

    def _progress_offline(self, completed: int, total: int, message: str = ""):
        if self.mpi_context.should_print(self.config.display.print_rank):
            self.progress_reporter.offline_progress(
                completed,
                total,
                message=self._with_time_complete(message),
            )

    def _progress_stream(self, message: str, stage: str, current: int):
        if self.mpi_context.should_print(self.config.display.print_rank):
            self.progress_reporter.stream_event(
                self._with_time_complete(message),
                stage=stage,
                current=current,
                total=0,
            )
