"""
MPI ranks of a run and the exchange of arrays between them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .data import PropagationBounds, SourceLayout

try:
    from mpi4py import MPI
except Exception:
    MPI = None


Array = np.ndarray


@dataclass
class MpiContext:
    """
    A class to hold the communicator, the rank and the number of ranks of a run.
    """

    comm: Any | None = None

    def __post_init__(self) -> None:
        if self.comm is None and MPI is not None:
            self.comm = MPI.COMM_WORLD

        self.rank = self.comm.Get_rank() if self.comm is not None else 0
        self.size = self.comm.Get_size() if self.comm is not None else 1

    @property
    def is_mpi(self) -> bool:

        return self.comm is not None and MPI is not None

    @property
    def is_parallel(self) -> bool:

        return self.size > 1

    @property
    def is_root(self) -> bool:

        return self.rank == 0

    def should_print(self, print_rank: int = 0) -> bool:

        return self.rank == print_rank

    def barrier(self) -> None:

        if self.is_mpi:
            self.comm.Barrier()

    def abort(self, error_code: int = 1) -> None:
        if self.is_mpi:
            self.comm.Abort(error_code)
        raise SystemExit(error_code)

    def split_source_range(self, global_size: int) -> SourceLayout:
        """
        Returns the start and the number of the source points of this rank as a SourceLayout.
        """

        start, count = split_range(global_size, self.rank, self.size)
        return SourceLayout(
            global_size=int(global_size),
            local_start=int(start),
            local_count=int(count),
        )

    def split_receiver_range(self, global_size: int) -> tuple[int, int]:
        """
        Returns the first receiver and the number of receivers of this rank.
        """

        return split_range(global_size, self.rank, self.size)

    def allreduce_bounds(self, local_bounds: PropagationBounds) -> PropagationBounds:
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

        t_min = self.comm.allreduce(float(local_bounds.t_min_delay), op=MPI.MIN)
        t_max = self.comm.allreduce(float(local_bounds.t_max_delay), op=MPI.MAX)
        if not np.isfinite(t_min):
            raise ValueError("No source points remain after applying source_region on any rank.")
        return PropagationBounds(t_min_delay=float(t_min), t_max_delay=float(t_max))

    def reduce_sum(self, local_array: Array, root: int = 0) -> Array | None:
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

    def allreduce_sum(self, local_array: Array) -> Array:
        """
        Adds the arrays of all ranks and returns the sum on every rank.
        """

        local = np.asarray(local_array)
        if not self.is_mpi:
            return np.array(local, copy=True)

        result = np.empty_like(local)
        self.comm.Allreduce(local, result, op=MPI.SUM)
        return result

    def bcast(self, value: Any, root: int = 0) -> Any:
        """
        Sends the value of root to every rank.
        """

        if not self.is_mpi:
            return value
        return self.comm.bcast(value, root=root)

    def allgather(self, value: Any) -> list[Any]:
        """
        Collects one value per rank into a list on every rank.
        """

        if not self.is_mpi:
            return [value]
        return self.comm.allgather(value)

    def hdf5_file_kwargs(self, parallel_io: bool) -> dict[str, Any]:
        """
        Returns the arguments for h5py.File, the mpio driver and the communicator if parallel_io is True.
        """

        if not parallel_io:
            return {}
        if not self.is_mpi:
            raise RuntimeError("parallel_io=true requires mpi4py and an MPI launch.")
        return {"driver": "mpio", "comm": self.comm}


def split_range(global_size: int, rank: int, size: int) -> tuple[int, int]:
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


def split_slices(global_size: int, size: int) -> list[slice]:
    slices: list[slice] = []
    for rank in range(size):
        start, count = split_range(global_size, rank, size)
        slices.append(slice(start, start + count))
    return slices


def normalize_for_mpi(array: Array, dtype: np.dtype | type | None = None) -> Array:
    arr = np.asarray(array, dtype=dtype)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr
