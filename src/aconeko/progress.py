"""
Progress lines of an aconeko run on stdout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
import sys
import time

from .data import AconekoConfig


PROGRESS_PREFIX = "[aconeko:progress]"
_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_MPI_RANK_ENVIRONMENT_KEYS = (
    "OMPI_COMM_WORLD_RANK",
    "PMI_RANK",
    "PMIX_RANK",
    "MV2_COMM_WORLD_RANK",
    "MPI_LOCALRANKID",
    "SLURM_PROCID",
)


def current_progress_rank(environment: dict[str, str] | None = None) -> int:
    """
    Returns the rank of this process from the variables of the MPI launcher, or 0 without them.
    """

    values = os.environ if environment is None else environment
    for name in _MPI_RANK_ENVIRONMENT_KEYS:
        if name not in values:
            continue
        try:
            rank = int(values[name])
        except (TypeError, ValueError):
            continue
        if rank >= 0:
            return rank
    return 0


def write_progress_line(line: str) -> None:
    """
    Writes one progress line to stdout in a single write call, to keep the lines of the ranks apart.
    """

    record = f"{str(line).rstrip(chr(10))}\n"
    encoded = record.encode(getattr(sys.stdout, "encoding", None) or "utf-8")
    try:
        descriptor = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):
        sys.stdout.write(record)
        sys.stdout.flush()
        return
    written = os.write(descriptor, encoded)
    if written != len(encoded):
        raise RuntimeError(
            "Progress write was partial: "
            f"{written}/{len(encoded)} bytes."
        )


def _token(value: object, label: str) -> str:
    text = str(value)
    if not _TOKEN_RE.fullmatch(text):
        raise ValueError(
            f"progress {label} must contain only letters, digits, '.', '_' or '-'."
        )
    return text


def _detail_value(value: object) -> str:
    """
    Returns one detail value as text without spaces.
    """

    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "none"
    if isinstance(value, float):
        return f"{value:.9g}"
    return re.sub(r"\s+", "_", str(value).strip()) or "empty"


def format_progress_line(
    solver: str,
    stage: str,
    current: int,
    total: int,
    /,
    **details: object,
) -> str:
    """
    Formats one progress line as [aconeko:progress] solver stage current/total name=value.
    """

    solver = _token(solver, "solver")
    stage = _token(stage, "stage")
    current = int(current)
    total = int(total)
    if current < 0 or total < 0:
        raise ValueError("progress counters must be non-negative.")
    if "rank" not in details:
        details = {"rank": current_progress_rank(), **details}
    suffix = "".join(
        f" {_token(key, 'detail key')}={_detail_value(value)}"
        for key, value in details.items()
    )
    return f"{PROGRESS_PREFIX} {solver} {stage} {current}/{total}{suffix}"


@dataclass
class ProgressReporter:
    """
    A class to print the progress of an offline or a streaming run.

    Parameters
    ----------
    config : AconekoConfig
        Settings, of which display.show_progress and display.refresh_interval are used.
    """

    config: AconekoConfig
    _last_print: float = field(default=0.0, init=False)
    _start_time: float = field(default_factory=time.time, init=False)

    def offline_progress(self, completed: int, total: int, message: str = ""):
        """
        Prints the share of finished steps of an offline run and the elapsed time.
        """

        # The last step is always printed
        if not self._enabled() or not self._should_print_now(force=completed >= total):
            return
        completed = max(0, int(completed))
        total = max(0, int(total))
        pct = 100.0 * completed / total if total else 0.0
        details = {
            "percent": f"{pct:.2f}",
            "elapsed": _format_seconds(time.time() - self._start_time),
        }
        if message:
            details["message"] = message
        write_progress_line(
            format_progress_line(
                "pipeline", "offline-step", completed, total, **details
            )
        )

    def stream_event(
        self,
        message: str,
        *,
        force: bool = False,
        stage: str = "stream-event",
        current: int = 0,
        total: int = 0,
    ):
        """
        Prints a message of the streaming solver with the elapsed time.
        """

        if not self._enabled() or not self._should_print_now(force=force):
            return
        write_progress_line(
            format_progress_line(
                "streaming",
                stage,
                current,
                total,
                elapsed=_format_seconds(time.time() - self._start_time),
                message=message,
            )
        )

    def flushed(self, output_file: str):
        self.stream_event(
            f"output_file={output_file}",
            force=True,
            stage="output-flushed",
        )

    def done(self, message: str = "done"):
        if not self._enabled():
            return
        write_progress_line(
            format_progress_line(
                "pipeline",
                "done",
                1,
                1,
                elapsed=_format_seconds(time.time() - self._start_time),
                message=message,
            )
        )

    def _enabled(self):
        return bool(self.config.display.show_progress)

    def _should_print_now(self, *, force: bool = False):
        if force:
            self._last_print = time.time()
            return True
        now = time.time()
        # Print at most one line per refresh_interval
        interval = max(0.0, float(self.config.display.refresh_interval))
        if self._last_print == 0.0 or now - self._last_print >= interval:
            self._last_print = now
            return True
        return False


def _format_seconds(seconds: float):
    """
    Formats the elapsed time in hours, minutes and seconds.
    """
    seconds = max(0.0, float(seconds))
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{sec:02d}s"
    if minutes:
        return f"{minutes:d}m{sec:02d}s"
    return f"{sec:d}s"
