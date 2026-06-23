"""
Progress lines of an aconeko run on stdout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time

from .data import AconekoConfig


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

    def reset(self):
        self._start_time = time.time()
        self._last_print = 0.0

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
        elapsed = _format_seconds(time.time() - self._start_time)
        suffix = f" | {message}" if message else ""
        print(
            f"[aconeko] progress {pct:6.2f}% | {completed}/{total} "
            f"| elapsed {elapsed}{suffix}",
            flush=True,
        )

    def stream_event(self, message: str, *, force: bool = False):
        """
        Prints a message of the streaming solver with the elapsed time.
        """

        if not self._enabled() or not self._should_print_now(force=force):
            return
        elapsed = _format_seconds(time.time() - self._start_time)
        print(f"[aconeko] {message} | elapsed {elapsed}", flush=True)

    def received_step(self, *, write_step: int, time_value: float, dt: float):
        self.stream_event(
            f"received write_step={write_step}, t={time_value:.6e}, dt={dt:.6e}"
        )

    def processed_step(self, *, output_step: int, time_value: float):
        self.stream_event(
            f"processed output_step={output_step}, t_star={time_value:.6e}"
        )

    def flushed(self, output_file: str):
        self.stream_event(f"flushed {output_file}", force=True)

    def done(self, message: str = "done"):
        if not self._enabled():
            return
        elapsed = _format_seconds(time.time() - self._start_time)
        print(f"[aconeko] {message} | elapsed {elapsed}", flush=True)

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
        return f"{hours:d}h {minutes:02d}m {sec:02d}s"
    if minutes:
        return f"{minutes:d}m {sec:02d}s"
    return f"{sec:d}s"
