"""
Writers for the acoustic pressure at the receivers in NPZ, serial HDF5 and parallel HDF5 files.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import os

import h5py
import numpy as np

from .data import AcousticBlock, AconekoConfig, ReceiverSet
from .mpi_utils import MpiContext, split_range
from .xdmf import write_mic_array_xdmf


Array = np.ndarray


class AcousticWriter(ABC):
    """
    Base class for acoustic output writers.
    """

    @abstractmethod
    def open(
        self,
        receivers: ReceiverSet,
        time_values: Array | None = None,
        time_complete: tuple[float, float] | Array | None = None,
    ):
        raise NotImplementedError

    @abstractmethod
    def write_block(self, block: AcousticBlock):
        raise NotImplementedError

    def write_blocks(self, blocks):
        """
        Writes a sequence of acoustic blocks one by one.
        """

        for block in blocks:
            self.write_block(block)

    def set_time_complete(self, time_complete: tuple[float, float] | Array | None):
        """
        Updates the time_complete interval, no action in the base class.
        """

    def flush(self):
        """
        Flushes buffered data to the output file.
        """

    @abstractmethod
    def close(self):
        raise NotImplementedError

    def abort(self):
        """
        Removes the partial output of a failed run.
        """


@dataclass
class NpzSignalWriter(AcousticWriter):
    """
    NPZ writer with time_vector, p_acou, p_loading, p_thickness and time_complete.
    The pressure arrays have shape (n_receivers, n_times).
    """

    config: AconekoConfig
    time_values: Array | None = None
    time_complete: Array | None = None
    n_receivers: int = 0
    _times: dict[int, float] = field(default_factory=dict)
    _p_acou: dict[int, Array] = field(default_factory=dict)
    _p_loading: dict[int, Array] = field(default_factory=dict)
    _p_thickness: dict[int, Array] = field(default_factory=dict)
    _write_count: int = 0
    _output_path: Path | None = None
    _staging_path: Path | None = None
    _prepared: bool = False

    def open(
        self,
        receivers: ReceiverSet,
        time_values: Array | None = None,
        time_complete: tuple[float, float] | Array | None = None,
    ):
        output_path = Path(self.config.output.output_file)
        _ensure_parent(output_path)
        self._output_path = output_path
        self._staging_path = _partial_output_path(output_path)
        self._staging_path.unlink(missing_ok=True)
        self.n_receivers = int(receivers.count)
        self.time_values = _dimensional_time_array(self.config, time_values)
        self.time_complete = _dimensional_time_complete(self.config, time_complete)
        self._times.clear()
        self._p_acou.clear()
        self._p_loading.clear()
        self._p_thickness.clear()
        self._write_count = 0
        self._prepared = False

    def write_block(self, block: AcousticBlock):
        self._require_open()
        values = _as_1d(block.p_acou, "block.p_acou")
        receiver_slice = _normalize_slice(block.observer_slice, self.n_receivers)
        self._assign(self._p_acou, block.time_index, receiver_slice, values)

        # Loading defaults to p_acou and thickness to zero
        loading = block.p_loading if block.p_loading is not None else block.p_acou
        thickness = block.p_thickness if block.p_thickness is not None else np.zeros_like(block.p_acou)
        self._assign(self._p_loading, block.time_index, receiver_slice, _as_1d(loading, "block.p_loading"))
        self._assign(self._p_thickness, block.time_index, receiver_slice, _as_1d(thickness, "block.p_thickness"))

        self._times[int(block.time_index)] = _dimensional_time_value(self.config, block.time_value)
        self._write_count += 1
        if self.config.output.update.enabled and _is_flush_step(self._write_count, self.config.output.update.flush_interval_steps):
            self.flush()

    def set_time_complete(self, time_complete: tuple[float, float] | Array | None):
        self.time_complete = _dimensional_time_complete(self.config, time_complete)

    def flush(self):
        self._require_open()
        output_file = self._require_staging_path()

        arrays = self._build_arrays()
        tmp_file = output_file.with_name(
            f".{output_file.stem}.tmp{output_file.suffix}"
        )
        with tmp_file.open("wb") as stream:
            np.savez(stream, **arrays)
        os.replace(tmp_file, output_file)

    def close(self):
        if self.n_receivers <= 0:
            return
        try:
            self.prepare()
            move_outputs_into_place([self])
        except BaseException:
            self.abort()
            raise

    def prepare(self):
        """
        Last flush of the NPZ data.
        """

        if self._prepared:
            return
        self._require_open()
        try:
            self.flush()
        except BaseException:
            self.abort()
            raise
        self._prepared = True

    def abort(self):
        if self._staging_path is not None:
            self._staging_path.unlink(missing_ok=True)
            self._staging_path.with_name(
                f".{self._staging_path.stem}.tmp{self._staging_path.suffix}"
            ).unlink(missing_ok=True)
        self._reset_open_state()

    def _assign(self, store: dict[int, Array], time_index: int, receiver_slice: slice, values: Array):
        time_index = int(time_index)
        if time_index not in store:
            store[time_index] = np.zeros(self.n_receivers, dtype=float)
        expected = receiver_slice.stop - receiver_slice.start
        if values.shape[0] != expected:
            raise ValueError(f"Block length {values.shape[0]} does not match observer slice length {expected}.")
        store[time_index][receiver_slice] = values

    def _build_arrays(self):
        sorted_indices = sorted(self._p_acou)
        if not sorted_indices:
            return {
                "time_vector": np.empty(0, dtype=float),
                "p_acou": np.empty((self.n_receivers, 0), dtype=float),
                "p_loading": np.empty((self.n_receivers, 0), dtype=float),
                "p_thickness": np.empty((self.n_receivers, 0), dtype=float),
                "time_complete": _time_complete_array(self.time_complete),
            }

        time_vector = np.array([self._times.get(i, _time_from_vector(self.time_values, i)) for i in sorted_indices], dtype=float)
        return {
            "time_vector": time_vector,
            "p_acou": np.column_stack([self._p_acou[i] for i in sorted_indices]),
            "p_loading": np.column_stack([self._p_loading[i] for i in sorted_indices]),
            "p_thickness": np.column_stack([self._p_thickness[i] for i in sorted_indices]),
            "time_complete": _time_complete_array(self.time_complete),
        }

    def _require_open(self):
        if self.n_receivers <= 0 or self._staging_path is None:
            raise RuntimeError("NpzSignalWriter.open() must be called before writing.")
        if self._prepared:
            raise RuntimeError("NpzSignalWriter is already prepared.")

    def _require_output_path(self):
        if self._output_path is None:
            raise RuntimeError("NpzSignalWriter.open() must be called before closing.")
        return self._output_path

    def _require_staging_path(self):
        if self._staging_path is None:
            raise RuntimeError("NpzSignalWriter.open() must be called before writing.")
        return self._staging_path

    def _reset_open_state(self):
        self.n_receivers = 0
        self._output_path = None
        self._staging_path = None
        self._prepared = False

    def _finished_files(self):
        if not self._prepared:
            raise RuntimeError("NpzSignalWriter must be prepared first.")
        return [(self._require_staging_path(), self._require_output_path())]


@dataclass
class Hdf5MicArrayWriter(AcousticWriter):
    """
    Serial HDF5 writer, one group timestep_N with time, DT and p_acou per output time.
    """

    config: AconekoConfig
    h5: h5py.File | None = None
    time_values: Array | None = None
    time_complete: Array | None = None
    n_receivers: int = 0
    topology_shape: tuple[int, ...] | None = None
    written_times: dict[int, float] = field(default_factory=dict)
    _write_count: int = 0
    _time_complete_dirty: bool = False
    _output_path: Path | None = None
    _staging_path: Path | None = None
    _staging_xdmf_path: Path | None = None
    _prepared: bool = False

    def open(
        self,
        receivers: ReceiverSet,
        time_values: Array | None = None,
        time_complete: tuple[float, float] | Array | None = None,
    ):
        output_file = Path(self.config.output.output_file)
        _ensure_parent(output_file)
        self._output_path = output_file
        self._staging_path = _partial_output_path(output_file)
        self._staging_xdmf_path = _partial_output_path(
            output_file.with_suffix(".xdmf")
        )
        self._staging_path.unlink(missing_ok=True)
        self._staging_xdmf_path.unlink(missing_ok=True)
        self.time_values = _dimensional_time_array(self.config, time_values)
        self.time_complete = _dimensional_time_complete(self.config, time_complete)
        self.n_receivers = int(receivers.count)
        self.topology_shape = None if receivers.topology is None else tuple(np.asarray(receivers.topology).shape)
        self.written_times.clear()
        self._write_count = 0
        self._prepared = False
        try:
            self.h5 = h5py.File(self._staging_path, "w")
            _ensure_static_structure(self.h5, receivers)
            _write_time_complete_attr(self.h5, self.time_complete)
            self._time_complete_dirty = False
        except BaseException:
            self.abort()
            raise

    def write_block(self, block: AcousticBlock):
        h5 = self._require_file()
        receiver_slice = _normalize_slice(block.observer_slice, self.n_receivers)
        values = _as_1d(block.p_acou, "block.p_acou")
        if values.shape[0] != receiver_slice.stop - receiver_slice.start:
            raise ValueError("p_acou length does not match observer slice length.")

        step_number = _hdf5_step_number(block.time_index)
        group = h5.require_group(f"timestep_{step_number}")
        time_value = _dimensional_time_value(self.config, block.time_value)
        group.attrs["time"] = time_value
        group.attrs["DT"] = self._dt_for_step(block.time_index, time_value)
        dset = _require_p_acou_dataset(group, self.n_receivers, _hdf5_output_dtype(self.config))
        dset[receiver_slice] = values.astype(dset.dtype, copy=False)

        self.written_times[step_number] = time_value
        self._write_count += 1
        self._maybe_flush_and_update_xdmf()

    def set_time_complete(self, time_complete: tuple[float, float] | Array | None):
        self.time_complete = _dimensional_time_complete(self.config, time_complete)
        self._time_complete_dirty = True

    def flush(self):
        if self.h5 is not None:
            self.h5.flush()

    def close(self):
        if self.h5 is None and not self._prepared:
            return
        try:
            self.prepare()
            move_outputs_into_place([self])
        except BaseException:
            self.abort()
            raise

    def prepare(self):
        """
        Last update of the HDF5 and XDMF files before the HDF5 file is closed.
        """

        if self._prepared:
            return
        if self.h5 is None:
            raise RuntimeError("Hdf5MicArrayWriter.open() must be called before preparing.")
        try:
            self._write_time_complete_if_dirty()
            self.flush()
            if self.config.output.write_xdmf:
                self._write_xdmf(final=True)
            self.h5.close()
            self.h5 = None
        except BaseException:
            self.abort()
            raise
        self._prepared = True

    def abort(self):
        if self.h5 is not None:
            self.h5.close()
            self.h5 = None
        if self._staging_path is not None:
            self._staging_path.unlink(missing_ok=True)
        if self._staging_xdmf_path is not None:
            self._staging_xdmf_path.unlink(missing_ok=True)
        self._reset_open_state()

    def _write_time_complete_if_dirty(self):
        if self.h5 is not None and self._time_complete_dirty:
            _write_time_complete_attr(self.h5, self.time_complete)
            self._time_complete_dirty = False

    def _dt_for_step(self, time_index: int, time_value: float):
        previous_index = int(time_index) - 1
        previous_step = _hdf5_step_number(previous_index)
        # DT from the previous written timestep or from time_values, else 0
        previous_time = self.written_times.get(previous_step)
        if previous_time is not None:
            return float(time_value) - float(previous_time)
        if self.time_values is not None:
            index = int(time_index)
            if 0 < index < len(self.time_values):
                return float(self.time_values[index] - self.time_values[index - 1])
            if index == 0 and len(self.time_values) > 1:
                return float(self.time_values[1] - self.time_values[0])
        return 0.0

    def _maybe_flush_and_update_xdmf(self):
        if not self.config.output.update.enabled:
            return
        if _is_flush_step(self._write_count, self.config.output.update.flush_interval_steps):
            self.flush()
        if self.config.output.write_xdmf and _is_flush_step(self._write_count, self.config.output.update.xdmf_update_interval_steps):
            self._write_xdmf()

    def _write_xdmf(self, *, final: bool = False):
        self.flush()
        # XDMF points to the partial HDF5 file until the final call
        write_mic_array_xdmf(
            self._require_staging_path(),
            self._require_staging_xdmf_path(),
            n_points=self.n_receivers,
            topology_shape=self.topology_shape,
            timesteps=self.written_times,
            point_precision=4,
            topology_precision=8,
            attribute_precision=np.dtype(_hdf5_output_dtype(self.config)).itemsize,
            hdf5_reference_name=(
                self._require_output_path().name
                if final
                else self._require_staging_path().name
            ),
            overwrite=True,
        )

    def _require_file(self):
        if self.h5 is None:
            raise RuntimeError("Hdf5MicArrayWriter.open() must be called before writing.")
        return self.h5

    def _require_output_path(self):
        if self._output_path is None:
            raise RuntimeError("Hdf5MicArrayWriter.open() must be called before closing.")
        return self._output_path

    def _require_staging_path(self):
        if self._staging_path is None:
            raise RuntimeError("Hdf5MicArrayWriter.open() must be called before writing.")
        return self._staging_path

    def _require_staging_xdmf_path(self):
        if self._staging_xdmf_path is None:
            raise RuntimeError("Hdf5MicArrayWriter.open() must be called before writing XDMF.")
        return self._staging_xdmf_path

    def _reset_open_state(self):
        self.n_receivers = 0
        self._output_path = None
        self._staging_path = None
        self._staging_xdmf_path = None
        self._prepared = False

    def _finished_files(self):
        if not self._prepared:
            raise RuntimeError("Hdf5MicArrayWriter must be prepared first.")
        files = [(self._require_staging_path(), self._require_output_path())]
        if self.config.output.write_xdmf:
            files.append((self._require_staging_xdmf_path(), self._require_output_path().with_suffix(".xdmf")))
        return files


@dataclass
class ParallelHdf5MicArrayWriter(AcousticWriter):
    """
    Parallel HDF5 writer, all ranks write p_acou into one file through h5py with MPI.
    """

    config: AconekoConfig
    mpi_context: MpiContext = field(default_factory=MpiContext)
    h5: h5py.File | None = None
    time_values: Array | None = None
    time_complete: Array | None = None
    n_receivers: int = 0
    topology_shape: tuple[int, ...] | None = None
    written_times: dict[int, float] = field(default_factory=dict)
    _write_count: int = 0
    _time_complete_dirty: bool = False
    _output_path: Path | None = None
    _staging_path: Path | None = None
    _staging_xdmf_path: Path | None = None
    _prepared: bool = False

    def open(
        self,
        receivers: ReceiverSet,
        time_values: Array | None = None,
        time_complete: tuple[float, float] | Array | None = None,
    ):
        if not h5py.get_config().mpi:
            raise RuntimeError("parallel_io=true requires h5py built with MPI support.")
        output_file = Path(self.config.output.output_file)
        _ensure_parent(output_file)
        self._output_path = output_file
        self._staging_path = _partial_output_path(output_file)
        self._staging_xdmf_path = _partial_output_path(
            output_file.with_suffix(".xdmf")
        )
        if self.mpi_context.is_root:
            self._staging_path.unlink(missing_ok=True)
            self._staging_xdmf_path.unlink(missing_ok=True)
        self.mpi_context.barrier()
        self.time_values = _dimensional_time_array(self.config, time_values)
        self.time_complete = _dimensional_time_complete(self.config, time_complete)
        self.n_receivers = int(receivers.count)
        self.topology_shape = None if receivers.topology is None else tuple(np.asarray(receivers.topology).shape)
        self.written_times.clear()
        self._write_count = 0
        self._prepared = False
        try:
            self.h5 = h5py.File(
                self._staging_path,
                "w",
                **self.mpi_context.hdf5_file_kwargs(parallel_io=True),
            )
            _ensure_static_structure(self.h5, receivers)
            _write_time_complete_attr(self.h5, self.time_complete)
            self._time_complete_dirty = False
            self.mpi_context.barrier()
        except BaseException:
            self.abort()
            raise

    def write_block(self, block: AcousticBlock):
        self.write_blocks([block])

    def write_blocks(self, blocks):
        blocks = list(blocks)
        if not blocks:
            return
        # Group the blocks by time index
        by_time: dict[int, list[AcousticBlock]] = {}
        for block in blocks:
            by_time.setdefault(int(block.time_index), []).append(block)
        for time_index in sorted(by_time):
            timestep_blocks = by_time[time_index]
            reference = timestep_blocks[0]
            reference_time = float(reference.time_value)
            # All blocks of a timestep must agree on its time
            if any(float(block.time_value) != reference_time for block in timestep_blocks[1:]):
                raise ValueError(
                    f"Blocks for time_index={time_index} disagree on time_value."
                )
            dataset = self._prepare_timestep(reference)
            for block in timestep_blocks:
                self._write_block_values(block, dataset)
            step_number = _hdf5_step_number(time_index)
            self.written_times[step_number] = _dimensional_time_value(
                self.config, reference_time
            )
            self._write_count += 1
            self._maybe_flush_and_update_xdmf()

    def _prepare_timestep(self, block: AcousticBlock):
        h5 = self._require_file()
        step_number = _hdf5_step_number(block.time_index)
        group = h5.require_group(f"timestep_{step_number}")
        time_value = _dimensional_time_value(self.config, block.time_value)
        group.attrs["time"] = time_value
        group.attrs["DT"] = self._dt_for_step(block.time_index, time_value)
        return _require_p_acou_dataset(
            group, self.n_receivers, _hdf5_output_dtype(self.config)
        )

    def _write_block_values(self, block: AcousticBlock, dataset):
        receiver_slice = _normalize_slice(block.observer_slice, self.n_receivers)
        values = _as_1d(block.p_acou, "block.p_acou")
        batch_count = receiver_slice.stop - receiver_slice.start
        if values.shape[0] != batch_count:
            raise ValueError("p_acou length does not match observer slice length.")
        if self.config.parallel.decomposition == "receiver":
            if batch_count > 0:
                dataset[receiver_slice] = values.astype(
                    dataset.dtype, copy=False
                )
        else:
            local_start, local_count = split_range(batch_count, self.mpi_context.rank, self.mpi_context.size)
            if local_count > 0:
                global_start = receiver_slice.start + local_start
                global_stop = global_start + local_count
                dataset[global_start:global_stop] = values[
                    local_start:local_start + local_count
                ].astype(dataset.dtype, copy=False)

    def set_time_complete(self, time_complete: tuple[float, float] | Array | None):
        self.time_complete = _dimensional_time_complete(self.config, time_complete)
        self._time_complete_dirty = True

    def flush(self):
        if self.h5 is not None:
            self.h5.flush()
            self.mpi_context.barrier()

    def close(self):
        if self.h5 is None and not self._prepared:
            return
        try:
            self.prepare()
            move_outputs_into_place([self])
        except BaseException:
            self.abort()
            raise

    def prepare(self):
        """
        Closes the HDF5 file on all ranks, rank 0 then writes the last XDMF if enabled.
        """

        if self._prepared:
            return
        if self.h5 is None:
            raise RuntimeError(
                "ParallelHdf5MicArrayWriter.open() must be called before preparing."
            )
        try:
            self._write_time_complete_if_dirty()
            self.flush()
            self.h5.close()
            self.h5 = None
            self.mpi_context.barrier()

            publication_error = None
            if self.mpi_context.is_root:
                try:
                    if self.config.output.write_xdmf:
                        self._write_xdmf(final=True)
                except BaseException as exc:
                    publication_error = f"{type(exc).__name__}: {exc}"
            publication_error = self.mpi_context.bcast(
                publication_error, root=0
            )
            if publication_error is not None:
                raise RuntimeError(
                    "Saving the parallel HDF5 output failed on rank 0: "
                    f"{publication_error}"
                )
        except BaseException:
            self.abort()
            raise
        self._prepared = True

    def abort(self):
        if self.h5 is not None:
            self.h5.close()
            self.h5 = None
        if self.mpi_context.is_root:
            if self._staging_path is not None:
                self._staging_path.unlink(missing_ok=True)
            if self._staging_xdmf_path is not None:
                self._staging_xdmf_path.unlink(missing_ok=True)
        self._reset_open_state()

    def _write_time_complete_if_dirty(self):
        if self.h5 is not None and self._time_complete_dirty:
            _write_time_complete_attr(self.h5, self.time_complete)
            self._time_complete_dirty = False
            self.mpi_context.barrier()

    def _dt_for_step(self, time_index: int, time_value: float):
        previous_index = int(time_index) - 1
        previous_step = _hdf5_step_number(previous_index)
        if previous_step in self.written_times:
            return float(time_value) - float(self.written_times[previous_step])
        if self.time_values is not None:
            index = int(time_index)
            if 0 < index < len(self.time_values):
                return float(self.time_values[index] - self.time_values[index - 1])
            if index == 0 and len(self.time_values) > 1:
                return float(self.time_values[1] - self.time_values[0])
        return 0.0

    def _maybe_flush_and_update_xdmf(self):
        if not self.config.output.update.enabled:
            return
        if _is_flush_step(self._write_count, self.config.output.update.flush_interval_steps):
            self.flush()
        if (
            self.config.output.write_xdmf
            and self.mpi_context.is_root
            and _is_flush_step(self._write_count, self.config.output.update.xdmf_update_interval_steps)
        ):
            self._write_xdmf()

    def _write_xdmf(self, *, final: bool = False):
        # XDMF reference as in Hdf5MicArrayWriter._write_xdmf
        write_mic_array_xdmf(
            self._require_staging_path(),
            self._require_staging_xdmf_path(),
            n_points=self.n_receivers,
            topology_shape=self.topology_shape,
            timesteps=self.written_times,
            point_precision=4,
            topology_precision=8,
            attribute_precision=np.dtype(_hdf5_output_dtype(self.config)).itemsize,
            hdf5_reference_name=(
                self._require_output_path().name
                if final
                else self._require_staging_path().name
            ),
            overwrite=True,
        )

    def _require_file(self):
        if self.h5 is None:
            raise RuntimeError("ParallelHdf5MicArrayWriter.open() must be called before writing.")
        return self.h5

    def _require_output_path(self):
        if self._output_path is None:
            raise RuntimeError(
                "ParallelHdf5MicArrayWriter.open() must be called before closing."
            )
        return self._output_path

    def _require_staging_path(self):
        if self._staging_path is None:
            raise RuntimeError(
                "ParallelHdf5MicArrayWriter.open() must be called before writing."
            )
        return self._staging_path

    def _require_staging_xdmf_path(self):
        if self._staging_xdmf_path is None:
            raise RuntimeError(
                "ParallelHdf5MicArrayWriter.open() must be called before writing XDMF."
            )
        return self._staging_xdmf_path

    def _reset_open_state(self):
        self.n_receivers = 0
        self._output_path = None
        self._staging_path = None
        self._staging_xdmf_path = None
        self._prepared = False

    def _finished_files(self):
        if not self._prepared:
            raise RuntimeError("ParallelHdf5MicArrayWriter must be prepared first.")
        files = [(self._require_staging_path(), self._require_output_path())]
        if self.config.output.write_xdmf:
            files.append((self._require_staging_xdmf_path(), self._require_output_path().with_suffix(".xdmf")))
        return files



def _partial_output_path(output_path: Path):
    return output_path.with_name(
        f".{output_path.stem}.partial{output_path.suffix}"
    )


def move_outputs_into_place(writers) -> None:
    """
    Moves the finished files of the writers to their output names.
    """

    writers = list(writers)
    if writers and isinstance(writers[0], ParallelHdf5MicArrayWriter):
        # Rank 0 moves the files, the other ranks get its error
        mpi_context = writers[0].mpi_context
        error = None
        if mpi_context.is_root:
            try:
                for writer in writers:
                    _move_into_place(writer)
            except BaseException as exc:
                error = f"{type(exc).__name__}: {exc}"
        error = mpi_context.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(f"Saving the parallel HDF5 output failed on rank 0: {error}")
    else:
        for writer in writers:
            _move_into_place(writer)

    for writer in writers:
        writer._reset_open_state()


def _move_into_place(writer) -> None:
    files = writer._finished_files()
    if not isinstance(writer, NpzSignalWriter):
        # Keep an existing HDF5 output and its XDMF file under the next free number
        output = files[0][1]
        xdmf = output.with_suffix(".xdmf")
        index = 1
        while os.path.lexists(_numbered(output, index)) or os.path.lexists(_numbered(xdmf, index)):
            index += 1
        for original in (output, xdmf):
            if os.path.lexists(original):
                os.replace(original, _numbered(original, index))
                print(f"[aconeko] archived existing output {original} as {_numbered(original, index)}")
        # Update the HDF5 name in the kept XDMF file
        kept = _numbered(xdmf, index)
        if os.path.lexists(kept):
            text = kept.read_text(encoding="utf-8")
            temporary = kept.with_name(f".{kept.name}.tmp")
            temporary.write_text(text.replace(f">{output.name}:", f">{_numbered(output, index).name}:"), encoding="utf-8")
            os.replace(temporary, kept)
    for temporary, output in files:
        os.replace(temporary, output)


def _numbered(path: Path, index: int):
    return path.with_name(f"{path.stem}_{index}{path.suffix}")


def _normalize_time_complete(time_complete: tuple[float, float] | Array | None):
    if time_complete is None:
        return None
    arr = np.asarray(time_complete, dtype=float)
    if arr.ndim == 1:
        if arr.size != 2:
            raise ValueError(f"1D time_complete must contain two values, got shape {arr.shape}.")
        return arr
    if arr.ndim == 2 and arr.shape[1] == 2:
        return arr
    raise ValueError(f"time_complete must have shape (2,) or (n_receivers, 2), got {arr.shape}.")


def _time_complete_array(time_complete: Array | None):
    if time_complete is None:
        return np.array([np.nan, np.nan], dtype=float)
    return np.asarray(time_complete, dtype=float)


def _time_scale(config: AconekoConfig):
    params = config.acoustic_parameters
    return float(params.length_scale) / float(params.velocity_scale)


def _dimensional_time_value(config: AconekoConfig, value: float):
    return float(value) * _time_scale(config)


def _dimensional_time_array(config: AconekoConfig, values: Array | None):
    if values is None:
        return None
    return np.asarray(values, dtype=float) * _time_scale(config)


def _dimensional_time_complete(config: AconekoConfig, time_complete: tuple[float, float] | Array | None):
    arr = _normalize_time_complete(time_complete)
    if arr is None:
        return None
    return arr * _time_scale(config)


def _write_time_complete_attr(h5: h5py.File, time_complete: Array | None):
    h5.attrs["time_complete"] = _shared_time_complete_array(time_complete)
    if "time_complete_path" in h5.attrs:
        del h5.attrs["time_complete_path"]
    if "time_complete" in h5:
        del h5["time_complete"]


def _shared_time_complete_array(time_complete: Array | None):
    arr = _time_complete_array(time_complete).astype(float, copy=False)
    if arr.ndim == 1:
        if arr.size < 2 or not np.all(np.isfinite(arr[:2])) or arr[0] > arr[1]:
            return np.array([np.nan, np.nan], dtype=float)
        return arr[:2]
    if arr.ndim == 2 and arr.shape[1] == 2:
        if arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
            return np.array([np.nan, np.nan], dtype=float)
        start = float(np.max(arr[:, 0]))
        end = float(np.min(arr[:, 1]))
        if start > end:
            return np.array([np.nan, np.nan], dtype=float)
        return np.array([start, end], dtype=float)
    raise ValueError(f"time_complete must have shape (2,) or (n_receivers, 2), got {arr.shape}.")


def _ensure_parent(path: str | Path):
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


def _ensure_static_structure(h5: h5py.File, receivers: ReceiverSet):
    static = h5.require_group("static")
    _replace_dataset(static, "points", np.asarray(receivers.points, dtype=np.float32))
    if receivers.topology is not None:
        _replace_dataset(static, "topology", np.asarray(receivers.topology, dtype=np.int64))


def _replace_dataset(group: h5py.Group, name: str, data: Array):
    if name in group:
        del group[name]
    group.create_dataset(name, data=data)


def _hdf5_output_dtype(config: AconekoConfig):
    return "f8" if config.output.hdf5_dtype == "float64" else "f4"


def _require_p_acou_dataset(group: h5py.Group, n_receivers: int, dtype: str = "f4"):
    if "p_acou" in group:
        dset = group["p_acou"]
        if dset.shape != (n_receivers,):
            raise ValueError(f"Existing p_acou dataset has shape {dset.shape}, expected {(n_receivers,)}.")
        return dset
    return group.create_dataset("p_acou", shape=(n_receivers,), dtype=dtype)


def _as_1d(array: Array, name: str):
    arr = np.asarray(array, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}.")
    return arr


def _normalize_slice(receiver_slice: slice, n_receivers: int):
    start = 0 if receiver_slice.start is None else int(receiver_slice.start)
    stop = n_receivers if receiver_slice.stop is None else int(receiver_slice.stop)
    if start < 0 or stop < start or stop > n_receivers:
        raise ValueError(f"Invalid observer slice {receiver_slice} for {n_receivers} receivers.")
    return slice(start, stop)


def _hdf5_step_number(time_index: int):
    index = int(time_index)
    return index + 1 if index >= 0 else index


def _time_from_vector(time_values: Array | None, time_index: int):
    if time_values is not None and 0 <= int(time_index) < len(time_values):
        return float(time_values[int(time_index)])
    return float(time_index)


def _is_flush_step(write_count: int, interval: int | None):
    if interval is None:
        return False
    interval = max(1, int(interval))
    return int(write_count) % interval == 0
