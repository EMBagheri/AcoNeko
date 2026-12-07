"""
Processing of the source timesteps into the pressure signals of the receivers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re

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
    SurfaceMetadata,
    SurfaceSet,
)
from .receivers import observer_batch_slices


Array = np.ndarray
PendingKey = tuple[int, int, int]


@dataclass(frozen=True)
class _SurfacePartition:
    surface_id: int | None
    metadata: SurfaceMetadata | None
    geometry: SourceGeometry
    local_mask: Array | None
    source_slice: slice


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
            if self.config.acoustic_analogy.model != "fwh_permeable":
                # Wall normals point out of the fluid, the analogies take them into the fluid
                source_geometry = replace(source_geometry, normals=-source_geometry.normals)
            with self.profiler.section("receiver_provider.get_receivers"):
                receivers = self.receiver_provider.get_receivers()
            self._print_run_recommendations(global_source_size, receivers)

            # Propagation delay bounds over all ranks
            with self.profiler.section("geometry.compute_local_bounds"):
                local_bounds = self._local_bounds_for_decomposition(source_geometry, receivers)
            with self.profiler.section("mpi.allreduce_bounds"):
                global_bounds = self.mpi_context.allreduce_bounds(local_bounds)
            self._last_time_complete = None

            if self.config.source.mode == "hdf5_batch":
                with self.profiler.section("processor.run_hdf5_total"):
                    self._run_hdf5(
                        source_layout=source_layout,
                        source_geometry=source_geometry,
                        receivers=receivers,
                        global_bounds=global_bounds,
                    )
            elif self.config.source.mode == "adios2_stream":
                with self.profiler.section("processor.run_adios2_total"):
                    self._run_adios2(
                        source_layout=source_layout,
                        source_geometry=source_geometry,
                        receivers=receivers,
                        global_bounds=global_bounds,
                    )
            else:
                raise ValueError(f"Unsupported source mode: {self.config.source.mode}")
            success = True
        finally:
            with self.profiler.section("source_reader.close"):
                self.source_reader.close()
            if success:
                self._publish_directivity_table()
                self.profiler.print_report(self.mpi_context, print_rank=self.config.display.print_rank)

    def _publish_directivity_table(self):
        """
        Writes the polar table of the directivity receivers for each output file.
        """

        if self.config.receiver.type != "directivity" or not self.mpi_context.is_root:
            return
        from .directivity import write_directivity_polar_table

        surface_writers = getattr(self, "_permeable_surface_writers", None) or {}
        outputs = [
            _surface_output_file(self.config.output.output_file, surface_id)
            for surface_id in sorted(surface_writers)
        ] or [Path(self.config.output.output_file)]
        for output_file in outputs:
            npz_path, csv_path = write_directivity_polar_table(self.config, output_file)
            if self.mpi_context.should_print(self.config.display.print_rank):
                print(f"[aconeko] polar table: {npz_path} and {csv_path}", flush=True)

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
        if observer_slices:
            return observer_slices
        if (
            self._uses_receiver_decomposition()
            and self.config.output.format == "hdf5"
            and self.config.parallel.parallel_io
        ):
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

        if self.config.output.format == "hdf5" and self.config.parallel.parallel_io:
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

        if self.config.acoustic_analogy.model == "fwh":
            self._print_fwh_memory_estimate(n_source, receivers)
        elif self.config.acoustic_analogy.model == "fwh_permeable":
            self._print_permeable_fwh_memory_estimate(n_source, receivers)

    def _print_fwh_memory_estimate(self, n_source: int, receivers: ReceiverSet):
        observer_slices = self._owned_observer_slices(receivers)
        if not observer_slices:
            return

        max_receiver_batch = max(int(s.stop) - int(s.start) for s in observer_slices)
        bytes_per_array = int(max_receiver_batch) * int(n_source) * np.dtype(float).itemsize
        working_array_count = 12 #Arrays of shape (n_receiver_batch, n_source)
        working_bytes = bytes_per_array * working_array_count
        print(
            "[aconeko] INFO: FWH estimated temporary array size per rank: "
            f"n_receiver_batch={max_receiver_batch}, n_source={int(n_source)}, "
            f"one_array={self._format_bytes(bytes_per_array)}, "
            f"roughly {self._format_bytes(working_bytes)}.",
            flush=True,
        )
        if working_bytes >= 2 * 1024**3 and self.config.streaming.observer_batch_size is None:
            print(
                "[aconeko] INFO: FWH temporary memory may be too large, "
                "consider setting streaming.observer_batch_size to smaller values",
                flush=True,
            )

    def _print_permeable_fwh_memory_estimate(self, n_source: int, receivers: ReceiverSet):
        observer_slices = self._owned_observer_slices(receivers)
        if not observer_slices:
            return

        max_receiver_batch = max(int(s.stop) - int(s.start) for s in observer_slices)
        local_source_count = int(self._source_layout_for_decomposition(n_source).local_count)
        n_entries = int(max_receiver_batch) * local_source_count
        coefficient_bytes = n_entries * 7 * np.dtype(float).itemsize
        print(
            "[aconeko] INFO: permeable FWH deposit map "
            "per rank: "
            f"n_receiver_batch={max_receiver_batch}, n_source_local={local_source_count}, "
            f"n_entries={n_entries}, 7 arrays, "
            f"approximately {self._format_bytes(coefficient_bytes)}.",
            flush=True,
        )

    @staticmethod
    def _format_bytes(nbytes: int):
        value = float(nbytes)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if value < 1024.0 or unit == "TB":
                return f"{value:.2f} {unit}"
            value /= 1024.0


    def _run_hdf5(self, *, source_layout, source_geometry, receivers: ReceiverSet, global_bounds):
        """
        Reads the HDF5 source steps in pairs and deposits them on the output time grid.
        """

        with self.profiler.section("source_reader.configure_observer_time_window"):
            if hasattr(self.source_reader, "configure_observer_time_window"):
                self.source_reader.configure_observer_time_window(global_bounds)

        with self.profiler.section("source_reader.iter_step_handles"):
            handles = list(self.source_reader.iter_step_handles())
        if len(handles) < 2:
            raise ValueError("At least two HDF5 source steps are required.")

        output_handles = handles
        if hasattr(self.source_reader, "output_step_handles"):
            output_handles = list(self.source_reader.output_step_handles())
        if len(output_handles) < 2:
            raise ValueError("At least two HDF5 output timesteps are required.")

        with self.profiler.section("temporal_scheme.initialize_from_read_and_output_steps"):
            if hasattr(self.temporal_scheme, "initialize_from_read_and_output_steps"):
                self.temporal_scheme.initialize_from_read_and_output_steps(handles, output_handles, global_bounds)
            else:
                self.temporal_scheme.initialize_from_steps(output_handles, global_bounds)
        time_values = self.temporal_scheme.output_times_for_tau()
        time_complete = self._time_complete_metadata(default_time_values=time_values)
        self._remember_time_complete(time_complete)

        if self._uses_deposit_method():
            self._run_hdf5_deposit(
                source_layout=source_layout,
                source_geometry=source_geometry,
                receivers=receivers,
                handles=handles,
                time_values=time_values,
                time_complete=time_complete,
            )
            return

        writer_active = self._should_open_writer()
        if writer_active:
            with self.profiler.section("writer.open"):
                self.writer.open(receivers, time_values=time_values, time_complete=time_complete)

        total_pairs = len(handles) - 1
        writer_success = False
        try:
            with self.profiler.section("source_reader.read_step"):
                previous_step = self.source_reader.read_step(handles[0], source_layout)
            for pair_index, current_handle in enumerate(handles[1:]):
                with self.profiler.section("source_reader.read_step"):
                    current_step = self.source_reader.read_step(current_handle, source_layout)
                with self.profiler.section("temporal_scheme.output_time_for_pair"):
                    output_time = self.temporal_scheme.output_time_for_pair(
                        previous_step,
                        current_step,
                        time_index=pair_index,
                    )
                self._process_step_pair(
                    source_geometry=source_geometry,
                    receivers=receivers,
                    step_pair=SourceStepPair(previous=previous_step, current=current_step),
                    time_index=output_time.time_index,
                    time_value=output_time.time_value,
                    writer_active=writer_active,
                )
                previous_step = current_step
                self._progress_offline(pair_index + 1, total_pairs, f"timestep {current_handle.step_index}")
            writer_success = True
        finally:
            if writer_active:
                with self.profiler.section("writer.close"):
                    self._finish_writer(self.writer, success=writer_success)

    def _run_hdf5_deposit(
        self,
        *,
        source_layout,
        source_geometry,
        receivers: ReceiverSet,
        handles: list[object],
        time_values: Array,
        time_complete: tuple[float, float] | Array | None = None,
    ):
        surface_partitions = self._stream_surface_partitions(
            source_layout=source_layout,
            source_geometry=source_geometry,
        )
        writer_active = self._should_open_writer()
        surface_writers = self._surface_writers(
            surface_partitions,
            writer_active=writer_active,
        )
        opened_writers: list[object] = []
        if writer_active:
            try:
                for partition in surface_partitions:
                    writer = surface_writers[partition.surface_id]
                    with self.profiler.section("writer.open"):
                        writer.open(
                            receivers,
                            time_values=time_values,
                            time_complete=time_complete,
                        )
                    opened_writers.append(writer)
            except BaseException:
                self._finish_writers(
                    opened_writers, success=False
                )
                raise

        pending_by_surface: dict[
            int | None, dict[PendingKey, AcousticBlock]
        ] = {
            partition.surface_id: {} for partition in surface_partitions
        }
        next_flush_index = 0
        total_pairs = len(handles) - 1
        writer_success = False
        try:
            with self.profiler.section("source_reader.read_step"):
                previous_step = self.source_reader.read_step(handles[0], source_layout)
            for pair_index, current_handle in enumerate(handles[1:]):
                with self.profiler.section("source_reader.read_step"):
                    current_step = self.source_reader.read_step(current_handle, source_layout)
                with self.profiler.section("temporal_scheme.validate_step_pair"):
                    self.temporal_scheme.validate_step_pair(previous_step.time, current_step.time)

                for partition in surface_partitions:
                    surface_id = partition.surface_id
                    self._deposit_step_pair(
                        pending=pending_by_surface[surface_id],
                        source_geometry=partition.geometry,
                        receivers=receivers,
                        step_pair=SourceStepPair(
                            previous=self._surface_step(
                                previous_step, partition
                            ),
                            current=self._surface_step(
                                current_step, partition
                            ),
                        ),
                        output_index_min=next_flush_index,
                        output_index_max=None,
                    )

                with self.profiler.section("temporal_scheme.ready_output_index_stop"):
                    ready_stop_candidate = self.temporal_scheme.ready_output_index_stop(current_step.time)
                ready_stop = max(next_flush_index, ready_stop_candidate)
                flush_stop = self._ready_flush_stop(next_flush_index, ready_stop)
                if flush_stop > next_flush_index:
                    for partition in surface_partitions:
                        surface_id = partition.surface_id
                        self._flush_deposited_indices(
                            pending=pending_by_surface[surface_id],
                            receivers=receivers,
                            time_indices=range(
                                next_flush_index, flush_stop
                            ),
                            writer_active=writer_active,
                            writer=surface_writers[surface_id],
                        )
                    next_flush_index = flush_stop

                previous_step = current_step
                self._progress_offline(pair_index + 1, total_pairs, f"timestep {current_handle.step_index}")

            common_final_stop = max(next_flush_index, len(time_values))
            for pending in pending_by_surface.values():
                if pending:
                    common_final_stop = max(
                        common_final_stop,
                        max(key[0] for key in pending) + 1,
                    )
            if self.mpi_context.is_mpi:
                common_final_stop = int(
                    max(self.mpi_context.allgather(common_final_stop))
                )

            surface_final_stops = []
            for partition in surface_partitions:
                surface_id = partition.surface_id
                surface_final_stops.append(
                    self._flush_remaining_deposited_indices(
                        pending=pending_by_surface[surface_id],
                        receivers=receivers,
                        next_flush_index=next_flush_index,
                        writer_active=writer_active,
                        minimum_stop=common_final_stop,
                        writer=surface_writers[surface_id],
                    )
                )
            if len(set(surface_final_stops)) > 1:
                raise RuntimeError(
                    "Per-surface HDF5 replay produced inconsistent output "
                    f"windows: {surface_final_stops}."
                )
            writer_success = True
        finally:
            if opened_writers:
                with self.profiler.section("writer.close"):
                    self._finish_writers(
                        opened_writers, success=writer_success
                    )


    def _run_adios2(self, *, source_layout, source_geometry, receivers: ReceiverSet, global_bounds):
        """
        Streams the source steps of several permeable surfaces into one output file per surface.
        """

        if self._uses_deposit_method():
            self._run_adios2_deposit(
                source_layout=source_layout,
                source_geometry=source_geometry,
                receivers=receivers,
                global_bounds=global_bounds,
            )
            return

        writer_active = self._should_open_writer()
        if writer_active:
            with self.profiler.section("writer.open"):
                self.writer.open(receivers, time_values=None, time_complete=None)

        previous_step: SourceStep | None = None
        first_source_time: float | None = None
        last_source_time: float | None = None
        output_index = 0
        step_count = 0

        writer_success = False
        try:
            for handle in self.source_reader.iter_step_handles():
                step_count += 1
                with self.profiler.section("source_reader.read_step"):
                    current_step = self.source_reader.read_step(handle, source_layout)
                self._progress_stream(
                    f"received write_step={handle.write_step}, t={handle.time:.6e}, dt={handle.dt:.6e}"
                )

                if first_source_time is None:
                    first_source_time = float(current_step.time)
                last_source_time = float(current_step.time)

                if previous_step is None:
                    previous_step = current_step
                    continue

                if self.temporal_scheme.bounds is None:
                    with self.profiler.section("temporal_scheme.initialize_streaming"):
                        self.temporal_scheme.initialize_streaming(previous_step, current_step, global_bounds)
                with self.profiler.section("temporal_scheme.output_time_for_pair"):
                    output_time = self.temporal_scheme.output_time_for_pair(
                        previous_step,
                        current_step,
                        time_index=output_index,
                    )

                if writer_active:
                    self._refresh_stream_time_complete(
                        first_source_time=first_source_time,
                        last_source_time=current_step.time,
                        last_output_index=output_index,
                        global_bounds=global_bounds,
                        update_writer=True,
                    )

                self._process_step_pair(
                    source_geometry=source_geometry,
                    receivers=receivers,
                    step_pair=SourceStepPair(previous=previous_step, current=current_step),
                    time_index=output_time.time_index,
                    time_value=output_time.time_value,
                    writer_active=writer_active,
                )
                self._progress_stream(
                    f"processed output_step={output_index + 1}, t_star={output_time.time_value:.6e}"
                )

                previous_step = current_step
                output_index += 1
            self._require_two_online_steps(step_count)
            if writer_active:
                self._update_stream_time_complete(
                    first_source_time=first_source_time,
                    last_source_time=last_source_time,
                    last_output_index=output_index - 1,
                    global_bounds=global_bounds,
                )
            writer_success = True
        finally:
            if writer_active:
                with self.profiler.section("writer.close"):
                    self._finish_writer(self.writer, success=writer_success)

    def _run_adios2_deposit(self, *, source_layout, source_geometry, receivers: ReceiverSet, global_bounds):
        surface_partitions = self._stream_surface_partitions(
            source_layout=source_layout,
            source_geometry=source_geometry,
        )
        if len(surface_partitions) == 1:
            self._run_adios2_single_deposit(
                source_layout=source_layout,
                source_geometry=source_geometry,
                receivers=receivers,
                global_bounds=global_bounds,
            )
            return

        writer_active = self._should_open_writer()
        surface_writers = self._surface_writers(
            surface_partitions,
            writer_active=writer_active,
        )
        opened_writers: list[object] = []
        if writer_active:
            try:
                for partition in surface_partitions:
                    writer = surface_writers[partition.surface_id]
                    with self.profiler.section("writer.open"):
                        writer.open(receivers, time_values=None, time_complete=None)
                    opened_writers.append(writer)
            except BaseException:
                self._finish_writers(
                    opened_writers, success=False
                )
                raise

        pending_by_surface: dict[int | None, dict[PendingKey, AcousticBlock]] = {
            partition.surface_id: {} for partition in surface_partitions
        }
        previous_step: SourceStep | None = None
        first_source_time: float | None = None
        last_source_time: float | None = None
        next_flush_index = 0
        pair_count = 0
        step_count = 0

        writer_success = False
        try:
            for handle in self.source_reader.iter_step_handles():
                step_count += 1
                with self.profiler.section("source_reader.read_step"):
                    current_step = self.source_reader.read_step(handle, source_layout)
                self._progress_stream(
                    f"received write_step={handle.write_step}, t={handle.time:.6e}, dt={handle.dt:.6e}"
                )

                if first_source_time is None:
                    first_source_time = float(current_step.time)
                last_source_time = float(current_step.time)

                if previous_step is None:
                    previous_step = current_step
                    continue

                if self.temporal_scheme.bounds is None:
                    with self.profiler.section("temporal_scheme.initialize_streaming"):
                        self.temporal_scheme.initialize_streaming(previous_step, current_step, global_bounds)
                else:
                    with self.profiler.section("temporal_scheme.validate_step_pair"):
                        self.temporal_scheme.validate_step_pair(previous_step.time, current_step.time)

                for partition in surface_partitions:
                    surface_id = partition.surface_id
                    self._deposit_step_pair(
                        pending=pending_by_surface[surface_id],
                        source_geometry=partition.geometry,
                        receivers=receivers,
                        step_pair=SourceStepPair(
                            previous=self._surface_step(previous_step, partition),
                            current=self._surface_step(current_step, partition),
                        ),
                        output_index_min=next_flush_index,
                        output_index_max=None,
                    )

                with self.profiler.section("temporal_scheme.ready_output_index_stop"):
                    ready_stop_candidate = self.temporal_scheme.ready_output_index_stop(current_step.time)
                ready_stop = max(next_flush_index, ready_stop_candidate)
                flush_stop = self._ready_flush_stop(next_flush_index, ready_stop)
                if flush_stop > next_flush_index:
                    if writer_active:
                        for writer in opened_writers:
                            self._refresh_stream_time_complete(
                                first_source_time=first_source_time,
                                last_source_time=current_step.time,
                                last_output_index=flush_stop - 1,
                                global_bounds=global_bounds,
                                update_writer=True,
                                writer=writer,
                            )
                    for partition in surface_partitions:
                        surface_id = partition.surface_id
                        self._flush_deposited_indices(
                            pending=pending_by_surface[surface_id],
                            receivers=receivers,
                            time_indices=range(next_flush_index, flush_stop),
                            writer_active=writer_active,
                            writer=surface_writers[surface_id],
                        )
                    next_flush_index = flush_stop

                self._progress_stream(
                    f"processed source_pair={pair_count + 1}, flushed_output_before={next_flush_index}"
                )
                previous_step = current_step
                pair_count += 1

            self._require_two_online_steps(step_count)
            common_final_stop = int(next_flush_index)
            for pending in pending_by_surface.values():
                if pending:
                    common_final_stop = max(
                        common_final_stop,
                        max(key[0] for key in pending) + 1,
                    )
            if self.mpi_context.is_mpi:
                common_final_stop = int(
                    max(self.mpi_context.allgather(common_final_stop))
                )

            surface_final_stops = []
            for partition in surface_partitions:
                surface_id = partition.surface_id
                surface_final_stops.append(
                    self._flush_remaining_deposited_indices(
                        pending=pending_by_surface[surface_id],
                        receivers=receivers,
                        next_flush_index=next_flush_index,
                        writer_active=writer_active,
                        minimum_stop=common_final_stop,
                        writer=surface_writers[surface_id],
                    )
                )
            if surface_final_stops:
                next_flush_index = surface_final_stops[0]
            self._progress_stream(f"final flush output_before={next_flush_index}")
            if writer_active:
                for writer in opened_writers:
                    self._update_stream_time_complete(
                        first_source_time=first_source_time,
                        last_source_time=last_source_time,
                        last_output_index=next_flush_index - 1,
                        global_bounds=global_bounds,
                        writer=writer,
                    )
            writer_success = True
        finally:
            if opened_writers:
                with self.profiler.section("writer.close"):
                    self._finish_writers(
                        opened_writers, success=writer_success
                    )

    def _run_adios2_single_deposit(
        self,
        *,
        source_layout,
        source_geometry,
        receivers: ReceiverSet,
        global_bounds,
    ):
        """
        Streams the source steps of one source surface into the output file.
        """

        writer_active = self._should_open_writer()
        if writer_active:
            with self.profiler.section("writer.open"):
                self.writer.open(receivers, time_values=None, time_complete=None)

        pending: dict[PendingKey, AcousticBlock] = {}
        previous_step: SourceStep | None = None
        first_source_time: float | None = None
        last_source_time: float | None = None
        next_flush_index = 0
        pair_count = 0
        step_count = 0

        writer_success = False
        try:
            for handle in self.source_reader.iter_step_handles():
                step_count += 1
                with self.profiler.section("source_reader.read_step"):
                    current_step = self.source_reader.read_step(handle, source_layout)
                self._progress_stream(
                    f"received write_step={handle.write_step}, t={handle.time:.6e}, dt={handle.dt:.6e}"
                )

                if first_source_time is None:
                    first_source_time = float(current_step.time)
                last_source_time = float(current_step.time)

                if previous_step is None:
                    previous_step = current_step
                    continue

                if self.temporal_scheme.bounds is None:
                    with self.profiler.section("temporal_scheme.initialize_streaming"):
                        self.temporal_scheme.initialize_streaming(previous_step, current_step, global_bounds)
                else:
                    with self.profiler.section("temporal_scheme.validate_step_pair"):
                        self.temporal_scheme.validate_step_pair(previous_step.time, current_step.time)

                self._deposit_step_pair(
                    pending=pending,
                    source_geometry=source_geometry,
                    receivers=receivers,
                    step_pair=SourceStepPair(previous=previous_step, current=current_step),
                    output_index_min=next_flush_index,
                    output_index_max=None,
                )

                with self.profiler.section("temporal_scheme.ready_output_index_stop"):
                    ready_stop_candidate = self.temporal_scheme.ready_output_index_stop(current_step.time)
                ready_stop = max(next_flush_index, ready_stop_candidate)
                flush_stop = self._ready_flush_stop(next_flush_index, ready_stop)
                if flush_stop > next_flush_index:
                    if writer_active:
                        self._refresh_stream_time_complete(
                            first_source_time=first_source_time,
                            last_source_time=current_step.time,
                            last_output_index=flush_stop - 1,
                            global_bounds=global_bounds,
                            update_writer=True,
                        )
                    self._flush_deposited_indices(
                        pending=pending,
                        receivers=receivers,
                        time_indices=range(next_flush_index, flush_stop),
                        writer_active=writer_active,
                    )
                    next_flush_index = flush_stop

                self._progress_stream(
                    f"processed source_pair={pair_count + 1}, flushed_output_before={next_flush_index}"
                )
                previous_step = current_step
                pair_count += 1

            self._require_two_online_steps(step_count)
            next_flush_index = self._flush_remaining_deposited_indices(
                pending=pending,
                receivers=receivers,
                next_flush_index=next_flush_index,
                writer_active=writer_active,
            )
            self._progress_stream(f"final flush output_before={next_flush_index}")
            if writer_active:
                self._update_stream_time_complete(
                    first_source_time=first_source_time,
                    last_source_time=last_source_time,
                    last_output_index=next_flush_index - 1,
                    global_bounds=global_bounds,
                )
            writer_success = True
        finally:
            if writer_active:
                with self.profiler.section("writer.close"):
                    self._finish_writer(self.writer, success=writer_success)

    def _stream_surface_partitions(
        self,
        *,
        source_layout: SourceLayout,
        source_geometry: SourceGeometry,
    ):
        surface_set = source_geometry.surface_set
        if (
            self.config.acoustic_analogy.model != "fwh_permeable"
            or surface_set is None
        ):
            return [
                _SurfacePartition(
                    surface_id=None,
                    metadata=None,
                    geometry=source_geometry,
                    local_mask=None,
                    source_slice=source_geometry.source_slice,
                )
            ]

        if len(surface_set.surfaces) == 1:
            surface = surface_set.surfaces[0]
            return [
                _SurfacePartition(
                    surface_id=surface.surface_id,
                    metadata=surface,
                    geometry=source_geometry,
                    local_mask=None,
                    source_slice=source_geometry.source_slice,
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
                    metadata=surface,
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

    def _surface_writers(
        self,
        partitions: list[_SurfacePartition],
        *,
        writer_active: bool,
    ):
        if len(partitions) == 1 or not writer_active:
            return {partition.surface_id: self.writer for partition in partitions}

        writers = {}
        for partition in partitions:
            assert partition.surface_id is not None
            output_file = _surface_output_file(
                self.config.output.output_file,
                partition.surface_id,
            )
            writers[partition.surface_id] = self._clone_writer_for_surface(
                surface_id=partition.surface_id,
                output_file=output_file,
            )
        self._permeable_surface_writers = dict(writers)
        return writers

    def _clone_writer_for_surface(self, *, surface_id: int, output_file: Path):
        writer_config = getattr(self.writer, "config", None)
        if writer_config is None:
            raise RuntimeError(
                "Multi-surface permeable FW-H output requires a writer with a "
                "config attribute."
            )
        surface_config = replace(
            writer_config,
            output=replace(writer_config.output, output_file=output_file),
        )
        kwargs = {"config": surface_config}
        if hasattr(self.writer, "mpi_context"):
            kwargs["mpi_context"] = self.writer.mpi_context
        try:
            return type(self.writer)(**kwargs)
        except TypeError as exc:
            raise RuntimeError(
                f"Writer {type(self.writer).__name__} cannot be cloned for "
                f"permeable surface_id={surface_id}."
            ) from exc


    def _process_step_pair(
        self,
        *,
        source_geometry,
        receivers: ReceiverSet,
        step_pair: SourceStepPair,
        time_index: int,
        time_value: float,
        writer_active: bool,
    ):
        reduced_blocks = []
        for observer_slice in self._owned_observer_slices(receivers):
            receiver_points = receivers.points[observer_slice]
            with self.profiler.section("acoustic_analogy.compute_partial"):
                local_block = self.acoustic_analogy.compute_partial(
                    source_geometry=source_geometry,
                    step_pair=step_pair,
                    receiver_points=receiver_points,
                    observer_slice=observer_slice,
                    time_index=time_index,
                    time_value=time_value,
                    geometry_model=self.geometry_model,
                    temporal_scheme=self.temporal_scheme,
                )
            with self.profiler.section("processor.reduce_block"):
                reduced_block = self._reduce_block(local_block)
            if writer_active and reduced_block is not None:
                reduced_blocks.append(reduced_block)
        if (
            writer_active
            and not reduced_blocks
            and self._uses_receiver_decomposition()
            and self.config.output.format == "hdf5"
            and self.config.parallel.parallel_io
        ):
            reduced_blocks.append(
                self._zero_block(
                    time_index=time_index,
                    time_value=time_value,
                    receiver_slice=self._receiver_owned_slice(receivers),
                )
            )
        if writer_active and reduced_blocks:
            with self.profiler.section("writer.write_block"):
                self.writer.write_blocks(reduced_blocks)

    def _deposit_step_pair(
        self,
        *,
        pending: dict[PendingKey, AcousticBlock],
        source_geometry,
        receivers: ReceiverSet,
        step_pair: SourceStepPair,
        output_index_min: int,
        output_index_max: int | None,
    ):
        for observer_slice in self._owned_observer_slices(receivers):
            receiver_points = receivers.points[observer_slice]
            with self.profiler.section("acoustic_analogy.compute_deposited_partials"):
                local_blocks = self.acoustic_analogy.compute_deposited_partials(
                    source_geometry=source_geometry,
                    step_pair=step_pair,
                    receiver_points=receiver_points,
                    observer_slice=observer_slice,
                    geometry_model=self.geometry_model,
                    temporal_scheme=self.temporal_scheme,
                    output_index_min=output_index_min,
                    output_index_max=output_index_max,
                )
            with self.profiler.section("processor.add_pending_blocks"):
                for block in local_blocks:
                    self._add_pending_block(pending, block)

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
        return (
            self.config.output.format == "hdf5"
            and self.config.parallel.parallel_io
            and self.config.output.update.reduction_block_size > 1
        )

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

    def _flush_remaining_deposited_indices(
        self,
        *,
        pending: dict[PendingKey, AcousticBlock],
        receivers: ReceiverSet,
        next_flush_index: int,
        writer_active: bool,
        minimum_stop: int | None = None,
        writer=None,
    ):
        local_final_stop = int(next_flush_index)
        if minimum_stop is not None:
            local_final_stop = max(local_final_stop, int(minimum_stop))
        if pending:
            local_final_stop = max(local_final_stop, max(key[0] for key in pending) + 1)

        if self.mpi_context.is_mpi:
            final_stop = int(max(self.mpi_context.allgather(local_final_stop)))
        else:
            final_stop = int(local_final_stop)

        if final_stop > next_flush_index:
            self._flush_deposited_indices(
                pending=pending,
                receivers=receivers,
                time_indices=range(next_flush_index, final_stop),
                writer_active=writer_active,
                writer=writer,
            )
        return final_stop

    def _flush_deposited_indices(
        self,
        *,
        pending: dict[PendingKey, AcousticBlock],
        receivers: ReceiverSet,
        time_indices,
        writer_active: bool,
        writer=None,
    ):
        if self._uses_batched_parallel_flush():
            self._flush_deposited_indices_batched(
                pending=pending,
                receivers=receivers,
                time_indices=time_indices,
                writer_active=writer_active,
                writer=writer,
            )
            return

        observer_slices = self._output_observer_slices(receivers)
        for time_index in time_indices:
            with self.profiler.section("temporal_scheme.output_time_for_index"):
                time_value = self.temporal_scheme.output_time_for_index(int(time_index))
            reduced_blocks = []
            for observer_slice in observer_slices:
                receiver_slice = self._normalized_observer_slice(observer_slice)
                key = (int(time_index), receiver_slice.start, receiver_slice.stop)
                block = pending.pop(key, None)
                if block is None:
                    with self.profiler.section("processor.zero_block"):
                        block = self._zero_block(time_index=int(time_index), time_value=time_value, receiver_slice=receiver_slice)
                with self.profiler.section("processor.reduce_block"):
                    reduced_block = self._reduce_block(block)
                if writer_active and reduced_block is not None:
                    reduced_blocks.append(reduced_block)
            if writer_active and reduced_blocks:
                with self.profiler.section("writer.write_block"):
                    target_writer = self.writer if writer is None else writer
                    target_writer.write_blocks(reduced_blocks)

    def _flush_deposited_indices_batched(
        self,
        *,
        pending: dict[PendingKey, AcousticBlock],
        receivers: ReceiverSet,
        time_indices,
        writer_active: bool,
        writer=None,
    ):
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
                    block = pending.pop(key, None)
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

                if writer_active:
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
            if writer_active and output_blocks:
                with self.profiler.section("writer.write_block"):
                    target_writer = self.writer if writer is None else writer
                    target_writer.write_blocks(output_blocks)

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
        if self.config.output.format == "hdf5" and self.config.parallel.parallel_io:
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
        if self.config.output.format == "npz":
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

    def _time_complete_metadata(self, *, default_time_values: Array | None = None):
        if hasattr(self.source_reader, "time_complete"):
            value = self.source_reader.time_complete()
            if value is not None:
                return value
        if default_time_values is not None and len(default_time_values) > 0:
            return (float(default_time_values[0]), float(default_time_values[-1]))
        return None

    def _remember_time_complete(self, time_complete):
        self._last_time_complete = time_complete
        return time_complete

    def _time_complete_text(self, time_complete=None):
        if time_complete is None:
            time_complete = getattr(self, "_last_time_complete", None)
        if time_complete is None:
            return "time_complete=[nan, nan]"
        arr = np.asarray(time_complete, dtype=float).reshape(-1)
        if arr.size < 2 or not np.all(np.isfinite(arr[:2])):
            return "time_complete=[nan, nan]"
        return f"time_complete=[{arr[0]:.6e}, {arr[1]:.6e}]"

    def _append_time_complete_to_message(self, message: str):
        return f"{message} | {self._time_complete_text()}"

    @staticmethod
    def _require_two_online_steps(step_count: int):
        if int(step_count) < 2:
            raise RuntimeError(
                "Source stream ended after "
                f"{int(step_count)} dynamic timestep(s), at least two "
                "are required."
            )

    def _compute_time_complete(
        self,
        *,
        first_source_time: float | None,
        last_source_time: float | None,
        first_output_index: int,
        last_output_index: int,
        global_bounds,
    ):
        if (
            first_source_time is None
            or last_source_time is None
            or last_output_index < first_output_index
            or self.temporal_scheme.dt_effective is None
        ):
            return (float("nan"), float("nan"))

        first_output_time = self.temporal_scheme.output_time_for_index(int(first_output_index))
        last_output_time = self.temporal_scheme.output_time_for_index(int(last_output_index))
        receiver_min = getattr(global_bounds, "receiver_min_delay", None)
        receiver_max = getattr(global_bounds, "receiver_max_delay", None)
        if receiver_min is not None and receiver_max is not None:
            receiver_min = np.asarray(receiver_min, dtype=float)
            receiver_max = np.asarray(receiver_max, dtype=float)
            complete_start = np.maximum(float(first_output_time), float(first_source_time) + receiver_max)
            complete_end = np.minimum(float(last_output_time), float(last_source_time) + receiver_min)
            time_complete = np.column_stack((complete_start, complete_end))
            invalid = time_complete[:, 0] > time_complete[:, 1]
            time_complete[invalid, :] = np.nan
            return time_complete

        complete_start = max(float(first_output_time), float(first_source_time) + float(global_bounds.t_max_delay))
        complete_end = min(float(last_output_time), float(last_source_time) + float(global_bounds.t_min_delay))
        if complete_start <= complete_end:
            return (float(complete_start), float(complete_end))
        return (float("nan"), float("nan"))

    def _refresh_stream_time_complete(
        self,
        *,
        first_source_time: float | None,
        last_source_time: float | None,
        last_output_index: int,
        global_bounds,
        update_writer: bool,
        writer=None,
    ):
        time_complete = self._compute_time_complete(
            first_source_time=first_source_time,
            last_source_time=last_source_time,
            first_output_index=0,
            last_output_index=int(last_output_index),
            global_bounds=global_bounds,
        )
        self._remember_time_complete(time_complete)
        target_writer = self.writer if writer is None else writer
        if update_writer and hasattr(target_writer, "set_time_complete"):
            with self.profiler.section("writer.set_time_complete"):
                target_writer.set_time_complete(time_complete)
        return time_complete

    def _update_stream_time_complete(
        self,
        *,
        first_source_time: float | None,
        last_source_time: float | None,
        last_output_index: int,
        global_bounds,
        writer=None,
    ):
        time_complete = self._refresh_stream_time_complete(
            first_source_time=first_source_time,
            last_source_time=last_source_time,
            last_output_index=last_output_index,
            global_bounds=global_bounds,
            update_writer=True,
            writer=writer,
        )
        return time_complete

    def _uses_deposit_method(self):
        return (
            self.config.acoustic_analogy.model == "curle"
            or self.config.acoustic_analogy.model == "fwh_permeable"
            or (self.config.acoustic_analogy.model == "fwh" and self.config.rotating_frame.enabled)
        )

    def _should_open_writer(self):
        if self.config.output.format == "hdf5" and self.config.parallel.parallel_io:
            return True
        return self.mpi_context.is_root

    @staticmethod
    def _finish_writer(writer, *, success: bool):
        if success:
            writer.close()
            return
        writer.abort()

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
            from .writers import move_outputs_into_place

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
                message=self._append_time_complete_to_message(message),
            )

    def _progress_stream(self, message: str):
        if self.mpi_context.should_print(self.config.display.print_rank):
            stage = "stream-event"
            current = 0
            patterns = (
                ("step-received", r"^received write_step=(\d+)"),
                ("step-processed", r"^processed output_step=(\d+)"),
                ("source-pair-processed", r"^processed source_pair=(\d+)"),
                ("output-flushed", r"^final flush output_before=(\d+)"),
            )
            for candidate_stage, pattern in patterns:
                match = re.match(pattern, message)
                if match is not None:
                    stage = candidate_stage
                    current = int(match.group(1))
                    if stage == "step-received":
                        current += 1
                    break
            self.progress_reporter.stream_event(
                self._append_time_complete_to_message(message),
                stage=stage,
                current=current,
                total=0,
            )
