"""
MPI ranks of a run and the exchange of arrays between them.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import numpy as np

from .data import PropagationBounds, SourceLayout

try:
    from mpi4py import MPI
except Exception as error:
    MPI = None
    _MPI_IMPORT_ERROR: BaseException | None = error
else:
    _MPI_IMPORT_ERROR = None


Array = np.ndarray
TYPED_GATHER_CHUNK_BYTES = 64 * 1024 * 1024
_MPI_INT_COUNT_MAX = int(np.iinfo(np.int32).max)

_MPI_RANK_ENVIRONMENT_KEYS = (
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "PMIX_RANK",
    "MV2_COMM_WORLD_RANK",
    "MPI_LOCALRANKID",
    "SLURM_PROCID",
)
_MPI_SIZE_ENVIRONMENT_KEYS = (
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_SIZE",
    "MV2_COMM_WORLD_SIZE",
    "SLURM_NTASKS",
)


def mpi_launch_detected(environment: dict[str, str] | None = None) -> bool:
    """
    Returns True if the variables of the MPI launcher show a rank or more than one process.
    """

    values = os.environ if environment is None else environment
    if any(name in values for name in _MPI_RANK_ENVIRONMENT_KEYS):
        return True
    for name in _MPI_SIZE_ENVIRONMENT_KEYS:
        try:
            if int(values.get(name, "1")) > 1:
                return True
        except (TypeError, ValueError):
            return True
    return False


def require_working_mpi_if_launched(*, force_serial: bool = False) -> None:
    """
    Raises RuntimeError if an MPI launch is detected but mpi4py cannot be imported.
    """

    if force_serial or MPI is not None or not mpi_launch_detected():
        return
    detail = (
        "unknown mpi4py import failure"
        if _MPI_IMPORT_ERROR is None
        else f"{type(_MPI_IMPORT_ERROR).__name__}: {_MPI_IMPORT_ERROR}"
    )
    raise RuntimeError(
        "An MPI launcher was detected, but mpi4py "
        f"could not be imported: {detail}."
    )


@dataclass
class MpiContext:
    """
    A class to hold the communicator, the rank and the number of ranks of a run.
    Without MPI the run has one rank, rank 0.

    Parameters
    ----------
    comm : MPI communicator, optional
        Communicator (default is MPI.COMM_WORLD if mpi4py is available).
    force_serial : bool
        Run as one rank without MPI (default is False).
    """

    comm: Any | None = None
    force_serial: bool = False

    def __post_init__(self):
        if self.force_serial and self.comm is not None:
            raise ValueError("force_serial cannot be combined with an MPI communicator.")
        if self.comm is None:
            require_working_mpi_if_launched(force_serial=self.force_serial)
        if self.comm is None and MPI is not None and not self.force_serial:
            self.comm = MPI.COMM_WORLD

        self.rank = self.comm.Get_rank() if self.comm is not None else 0
        self.size = self.comm.Get_size() if self.comm is not None else 1

    @property
    def is_mpi(self):

        return self.comm is not None and MPI is not None

    @property
    def is_parallel(self):

        return self.size > 1

    @property
    def is_root(self):

        return self.rank == 0

    def should_print(self, print_rank: int = 0):

        return self.rank == print_rank

    def barrier(self):

        if self.is_mpi:
            self.comm.Barrier()

    def abort(self, error_code: int = 1):
        if self.is_mpi:
            self.comm.Abort(error_code)
        raise SystemExit(error_code)

    def split_source_range(self, global_size: int):
        """
        Returns the start and the number of the source points of this rank as a SourceLayout.
        """

        start, count = split_range(global_size, self.rank, self.size)
        return SourceLayout(
            global_size=int(global_size),
            local_start=int(start),
            local_count=int(count),
        )

    def split_receiver_range(self, global_size: int):
        """
        Returns the first receiver and the number of receivers of this rank.
        """

        return split_range(global_size, self.rank, self.size)

    def allreduce_bounds(self, local_bounds: PropagationBounds):
        """
        Reduces the delay bounds of the local source points over all ranks.

        Parameters
        ----------
        local_bounds : PropagationBounds
            t_min_delay and t_max_delay of this rank (receiver_min_delay and receiver_max_delay if given).

        Returns
        -------
        PropagationBounds
            Smallest and largest delay over all ranks.
        """

        if not self.is_mpi:
            if not np.isfinite(local_bounds.t_min_delay):
                raise ValueError("No source points remain after applying source_region.")
            return local_bounds

        # Delay bounds of each receiver if given
        if local_bounds.receiver_min_delay is not None and local_bounds.receiver_max_delay is not None:
            local_min = np.asarray(local_bounds.receiver_min_delay, dtype=float)
            local_max = np.asarray(local_bounds.receiver_max_delay, dtype=float)
            receiver_min = np.empty_like(local_min)
            receiver_max = np.empty_like(local_max)
            self.comm.Allreduce(local_min, receiver_min, op=MPI.MIN)
            self.comm.Allreduce(local_max, receiver_max, op=MPI.MAX)
            finite = np.isfinite(receiver_min)
            if not np.any(finite):
                raise ValueError("No source points remain after applying source_region on any rank.")
            return PropagationBounds(
                t_min_delay=float(np.min(receiver_min[finite])),
                t_max_delay=float(np.max(receiver_max[finite])),
                receiver_min_delay=receiver_min,
                receiver_max_delay=receiver_max,
            )

        t_min = self.comm.allreduce(float(local_bounds.t_min_delay), op=MPI.MIN)
        t_max = self.comm.allreduce(float(local_bounds.t_max_delay), op=MPI.MAX)
        if not np.isfinite(t_min):
            raise ValueError("No source points remain after applying source_region on any rank.")
        return PropagationBounds(t_min_delay=float(t_min), t_max_delay=float(t_max))

    def reduce_sum(self, local_array: Array, root: int = 0):
        """
        Adds the arrays of all ranks on root.
        The other ranks get None.
        """

        local = np.asarray(local_array)
        if not self.is_mpi:
            return np.array(local, copy=True)

        result = np.empty_like(local) if self.rank == root else None
        self.comm.Reduce(local, result, op=MPI.SUM, root=root)
        return result

    def allreduce_sum(self, local_array: Array):
        """
        Adds the arrays of all ranks and returns the sum on every rank.
        """

        local = np.asarray(local_array)
        if not self.is_mpi:
            return np.array(local, copy=True)

        result = np.empty_like(local)
        self.comm.Allreduce(local, result, op=MPI.SUM)
        return result

    def bcast(self, value: Any, root: int = 0):
        """
        Sends the value of root to every rank.
        """

        if not self.is_mpi:
            return value
        return self.comm.bcast(value, root=root)

    def allgather(self, value: Any):
        """
        Collects one value per rank into a list on every rank.
        """

        if not self.is_mpi:
            return [value]
        return self.comm.allgather(value)

    def gather(self, value: Any, root: int = 0):
        if not self.is_mpi:
            return [value] if self.rank == root else None
        return self.comm.gather(value, root=root)

    def gather_owned_array(
        self,
        local_array: Array | None,
        shape: tuple[int, ...],
        dtype: np.dtype | type,
        owner: int,
        root: int = 0,
        *,
        chunk_bytes: int = TYPED_GATHER_CHUNK_BYTES,
    ):
        owner = int(owner)
        root = int(root)
        if owner < 0 or owner >= self.size:
            raise ValueError(
                "gather_owned_array owner is outside the communicator."
            )
        if root < 0 or root >= self.size:
            raise ValueError(
                "gather_owned_array root is outside the communicator."
            )
        try:
            shape = tuple(int(value) for value in shape)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "gather_owned_array shape must contain integer dimensions."
            ) from error
        if any(value < 0 for value in shape):
            raise ValueError(
                "gather_owned_array shape dimensions must be non-negative."
            )
        if (
            isinstance(chunk_bytes, (bool, np.bool_))
            or not isinstance(chunk_bytes, (int, np.integer))
            or int(chunk_bytes) < 1
        ):
            raise ValueError(
                "gather_owned_array chunk_bytes must be a positive integer."
            )
        chunk_bytes = min(int(chunk_bytes), _MPI_INT_COUNT_MAX)
        dtype = np.dtype(dtype)
        mpi_dtype = None if MPI is None else MPI._typedict.get(dtype.char)

        total = 1
        for dimension in shape:
            total *= dimension

        prepared = None
        result = None
        preparation_error = None
        preparation_exception = None
        try:
            if mpi_dtype is None and self.is_mpi:
                raise TypeError(
                    f"gather_owned_array dtype {dtype} has no MPI typed mapping."
                )
            if dtype.itemsize > chunk_bytes:
                raise ValueError(
                    "gather_owned_array chunk_bytes is smaller than one "
                    f"{dtype} element."
                )
            if self.rank == owner:
                if local_array is None:
                    raise ValueError(
                        "gather_owned_array owner did not supply an array."
                    )
                prepared = normalize_for_mpi(local_array, dtype=dtype)
                if prepared.shape != shape:
                    raise ValueError(
                        "gather_owned_array owner shape mismatch: "
                        f"got {prepared.shape}, expected {shape}."
                    )
            elif local_array is not None:
                raise ValueError(
                    "Only gather_owned_array's owner may supply an array."
                )
            if self.rank == root:
                result = (
                    prepared
                    if owner == root
                    else np.empty(shape, dtype=dtype, order="C")
                )
        except BaseException as error:
            preparation_exception = error
            preparation_error = (type(error).__name__, str(error))

        failures = self.allgather(preparation_error)
        first_failure = next(
            (
                (rank, failure)
                for rank, failure in enumerate(failures)
                if failure is not None
            ),
            None,
        )
        if first_failure is not None:
            failed_rank, (error_type, message) = first_failure
            failure = RuntimeError(
                "MPI typed owned-array gather preparation failed on "
                f"rank {failed_rank}: {error_type}: {message}"
            )
            if failed_rank == self.rank and preparation_exception is not None:
                raise failure from preparation_exception
            raise failure

        if not self.is_mpi:
            return (
                np.array(result, copy=True)
                if self.rank == root
                else None
            )
        if owner == root:
            return result if self.rank == root else None

        elements_per_chunk = max(1, chunk_bytes // dtype.itemsize)
        elements_per_chunk = min(elements_per_chunk, _MPI_INT_COUNT_MAX)
        local_flat = (
            prepared.reshape(total)
            if self.rank == owner
            else np.empty(0, dtype=dtype)
        )
        result_flat = result.reshape(total) if self.rank == root else None
        counts = [0] * self.size
        displacements = [0] * self.size
        for start in range(0, total, elements_per_chunk):
            stop = min(start + elements_per_chunk, total)
            count = stop - start
            counts[owner] = count
            send = (
                local_flat[start:stop]
                if self.rank == owner
                else local_flat
            )
            receive = (
                [
                    result_flat[start:stop],
                    counts,
                    displacements,
                    mpi_dtype,
                ]
                if self.rank == root
                else None
            )
            self.comm.Gatherv(send, receive, root=root)
        return result

    def alltoall(self, values: Any):
        if not self.is_mpi:
            if len(values) != 1:
                raise ValueError("Serial alltoall requires exactly one value.")
            return [values[0]]
        return self.comm.alltoall(values)

    def gather_rows(self, local_array: Array, global_rows: int, root: int = 0):
        global_rows = int(global_rows)
        if global_rows < 0:
            raise ValueError("global_rows must be non-negative.")
        local = normalize_for_mpi(local_array)
        if local.ndim < 1:
            raise ValueError("gather_rows requires an array with at least one dimension.")
        _, expected_rows = split_range(global_rows, self.rank, self.size)
        if local.shape[0] != expected_rows:
            raise ValueError(
                "gather_rows local row count does not match split_range: "
                f"got {local.shape[0]}, expected {expected_rows}."
            )
        if not self.is_mpi:
            return np.array(local, copy=True)

        trailing_shape = tuple(local.shape[1:])
        trailing_size = int(np.prod(trailing_shape, dtype=np.int64))
        counts = []
        displacements = []
        for rank in range(self.size):
            start, count = split_range(global_rows, rank, self.size)
            counts.append(int(count * trailing_size))
            displacements.append(int(start * trailing_size))

        result = (
            np.empty((global_rows, *trailing_shape), dtype=local.dtype)
            if self.rank == root
            else None
        )
        mpi_dtype = MPI._typedict[local.dtype.char]
        receive = (
            [result, counts, displacements, mpi_dtype]
            if self.rank == root
            else None
        )
        self.comm.Gatherv(local, receive, root=root)
        return result

    def hdf5_file_kwargs(self, parallel_io: bool):
        """
        Returns the arguments for h5py.File, the mpio driver and the communicator if parallel_io is True.
        """

        if not parallel_io:
            return {}
        if not self.is_mpi:
            raise RuntimeError("parallel_io=true requires mpi4py and an MPI launch.")
        return {"driver": "mpio", "comm": self.comm}


def split_range(global_size: int, rank: int, size: int):
    """
    Returns the start and count of the items of rank when global_size items are split over size ranks.
    """

    if global_size < 0:
        raise ValueError("global_size must be non-negative.")
    if size < 1:
        raise ValueError("size must be positive.")
    if rank < 0 or rank >= size:
        raise ValueError("rank must satisfy 0 <= rank < size.")

    base = global_size // size
    remainder = global_size % size

    # The first remainder ranks get one item more
    if rank < remainder:
        count = base + 1
        start = rank * count
    else:
        count = base
        start = remainder * (base + 1) + (rank - remainder) * base

    return int(start), int(count)


def normalize_for_mpi(array: Array, dtype: np.dtype | type | None = None):
    arr = np.asarray(array, dtype=dtype)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr
