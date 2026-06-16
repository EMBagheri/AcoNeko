"""
Timing of named sections of a run.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterator


@dataclass
class TimingRecord:
    """
    Inclusive and exclusive time and calls of one section.
    """

    inclusive: float = 0.0
    exclusive: float = 0.0
    count: int = 0

    @property
    def average(self) -> float:
        return self.inclusive / self.count if self.count else 0.0


@dataclass
class _ActiveSection:
    name: str
    start: float
    child_time: float = 0.0


@dataclass
class TimeProfiler:
    """
    A class to time nested sections of a run when enabled.
    """

    enabled: bool = False
    records: dict[str, TimingRecord] = field(default_factory=lambda: defaultdict(TimingRecord))
    _stack: list[_ActiveSection] = field(default_factory=list)

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        """
        Times one named block.
        """

        if not self.enabled:
            yield
            return

        active = _ActiveSection(name=name, start=perf_counter())
        self._stack.append(active)
        try:
            yield
        finally:
            now = perf_counter()
            popped = self._stack.pop()
            elapsed = float(now - popped.start)
            exclusive = max(0.0, elapsed - popped.child_time)

            record = self.records[popped.name]
            record.inclusive += elapsed
            record.exclusive += exclusive
            record.count += 1

            if self._stack:
                self._stack[-1].child_time += elapsed

    def snapshot(self) -> dict[str, tuple[float, float, int]]:
        """
        Totals of each section on this rank.
        """

        return {
            name: (record.inclusive, record.exclusive, record.count)
            for name, record in self.records.items()
        }

    def print_report(self, mpi_context, *, print_rank: int = 0) -> None:
        """
        Prints the times of each section over all ranks on print_rank.
        """

        if not self.enabled:
            return

        gathered = mpi_context.allgather(self.snapshot())

        if not mpi_context.should_print(print_rank):
            return

        rows = []
        names = sorted({name for rank_data in gathered for name in rank_data})
        for name in names:
            inclusive = []
            exclusive = []
            counts = []
            for rank_data in gathered:
                inc, exc, count = rank_data.get(name, (0.0, 0.0, 0))
                inclusive.append(float(inc))
                exclusive.append(float(exc))
                counts.append(int(count))

            n_ranks = len(inclusive)
            inc_sum = sum(inclusive)
            exc_sum = sum(exclusive)
            inc_mean = inc_sum / n_ranks if n_ranks else 0.0
            exc_mean = exc_sum / n_ranks if n_ranks else 0.0
            inc_min = min(inclusive) if inclusive else 0.0
            inc_max = max(inclusive) if inclusive else 0.0
            count_sum = sum(counts)
            count_max = max(counts) if counts else 0
            avg_per_call = inc_sum / count_sum if count_sum else 0.0
            rows.append((inc_max, name, count_sum, count_max, inc_sum, inc_mean, exc_sum, exc_mean, inc_min, inc_max, avg_per_call))

        total_reference = 0.0
        for _, name, _, _, _, inc_mean, _, _, _, _, _ in rows:
            if name == "processor.run_hdf5_total":
                total_reference = float(inc_mean)
                break
        if total_reference <= 0.0:
            for _, name, _, _, _, inc_mean, _, _, _, _, _ in rows:
                if name == "processor.run_adios2_total":
                    total_reference = float(inc_mean)
                    break
        if total_reference <= 0.0 and rows:
            total_reference = max(float(row[9]) for row in rows)

        rows.sort(reverse=True)

        print("\n[aco_neko] profiling summary")
        print("[aco_neko] times are accumulated wall-clock seconds and MPI columns are over ranks")
        print("[aco_neko] inc = inclusive time, exc = exclusive time")
        print("[aco_neko] percent columns are mean/rank divided by total run mean/rank")
        header = (
            f"{'section':45s} {'calls(sum)':>10s} {'calls(max)':>10s} "
            f"{'inc_sum':>12s} {'inc_mean':>12s} {'inc%':>8s} "
            f"{'exc_sum':>12s} {'exc_mean':>12s} {'exc%':>8s} "
            f"{'min/rank':>12s} {'max/rank':>12s} {'inc_avg/call':>13s}"
        )
        print(header)
        print("-" * len(header))
        for _, name, count_sum, count_max, inc_sum, inc_mean, exc_sum, exc_mean, inc_min, inc_max, avg_per_call in rows:
            inc_percent = 100.0 * inc_mean / total_reference if total_reference > 0.0 else 0.0
            exc_percent = 100.0 * exc_mean / total_reference if total_reference > 0.0 else 0.0
            print(
                f"{name:45s} {count_sum:10d} {count_max:10d} "
                f"{inc_sum:12.6f} {inc_mean:12.6f} {inc_percent:7.2f}% "
                f"{exc_sum:12.6f} {exc_mean:12.6f} {exc_percent:7.2f}% "
                f"{inc_min:12.6f} {inc_max:12.6f} {avg_per_call:13.6f}"
            )
