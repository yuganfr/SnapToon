"""
modules/performance_monitor.py — Frame-rate and pipeline timing for SnapToon V5.

PerformanceMonitor records per-section timing across a rolling window of frames
and exposes a PerformanceSnapshot summary.

Memory usage is obtained from psutil if available; otherwise 0.0 is returned.
psutil is NOT a hard dependency.
"""

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ── Optional psutil import ────────────────────────────────────────────────────

try:
    import psutil as _psutil  # type: ignore
    _PSUTIL_AVAILABLE = True
except ImportError:
    _psutil = None  # type: ignore
    _PSUTIL_AVAILABLE = False


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class PerformanceSnapshot:
    """Aggregated performance metrics at a point in time."""
    fps: float
    frame_time_ms: float
    tracker_time_ms: float
    cartoon_time_ms: float
    total_pipeline_ms: float
    memory_mb: float            # process RSS in MB; 0.0 if psutil unavailable


# ── Monitor ───────────────────────────────────────────────────────────────────

class PerformanceMonitor:
    """
    Measures per-frame and per-section processing time.

    Typical usage::

        monitor = PerformanceMonitor(window=30)

        # inside the frame loop:
        monitor.begin_frame()
        # ... run tracker ...
        monitor.end_section("tracker")
        # ... run cartoon ...
        monitor.end_section("cartoon")
        monitor.end_frame()

        snap = monitor.snapshot()
        monitor.warn_if_slow(threshold_ms=50.0)
    """

    def __init__(self, window: int = 30) -> None:
        self._window = max(1, window)

        # Rolling window of full frame durations (seconds)
        self._frame_times: deque[float] = deque(maxlen=self._window)

        # Rolling window of wall-clock timestamps at each frame start (for FPS)
        self._frame_starts: deque[float] = deque(maxlen=self._window + 1)

        # Per-section rolling windows (seconds)
        self._section_times: dict[str, deque[float]] = {}

        # State for the current in-flight frame
        self._frame_start: Optional[float] = None
        self._last_checkpoint: Optional[float] = None
        self._current_sections: dict[str, float] = {}   # section → elapsed so far

    # ── Frame lifecycle ───────────────────────────────────────────────────────

    def begin_frame(self) -> None:
        """Mark the start of a new frame."""
        now = time.perf_counter()
        self._frame_start = now
        self._last_checkpoint = now
        self._current_sections = {}

    def end_section(self, name: str) -> None:
        """
        Record elapsed time since begin_frame() or the last end_section() call.

        The measurement is accumulated into a named bucket so the same section
        name may be called more than once per frame (values are summed).
        """
        if self._last_checkpoint is None:
            logger.debug("PerformanceMonitor.end_section called before begin_frame")
            return
        now = time.perf_counter()
        elapsed = now - self._last_checkpoint
        self._last_checkpoint = now
        self._current_sections[name] = self._current_sections.get(name, 0.0) + elapsed

    def end_frame(self) -> None:
        """
        Mark the end of the current frame and flush section data to rolling windows.
        """
        if self._frame_start is None:
            logger.debug("PerformanceMonitor.end_frame called before begin_frame")
            return

        now = time.perf_counter()
        frame_elapsed = now - self._frame_start

        self._frame_starts.append(self._frame_start)
        self._frame_times.append(frame_elapsed)

        # Flush section times into their rolling windows
        for section, elapsed in self._current_sections.items():
            if section not in self._section_times:
                self._section_times[section] = deque(maxlen=self._window)
            self._section_times[section].append(elapsed)

        self._frame_start = None
        self._last_checkpoint = None
        self._current_sections = {}

    # ── Queries ───────────────────────────────────────────────────────────────

    def fps(self) -> float:
        """
        Estimated frames per second over the rolling window.

        Returns 0.0 if fewer than two frames have been recorded.
        """
        starts = self._frame_starts
        if len(starts) < 2:
            return 0.0
        elapsed = starts[-1] - starts[0]
        return (len(starts) - 1) / elapsed if elapsed > 0 else 0.0

    def snapshot(self) -> PerformanceSnapshot:
        """Return a PerformanceSnapshot with current rolling-window averages."""
        return PerformanceSnapshot(
            fps=self.fps(),
            frame_time_ms=self._mean_ms(self._frame_times),
            tracker_time_ms=self._mean_ms(self._section_times.get("tracker")),
            cartoon_time_ms=self._mean_ms(self._section_times.get("cartoon")),
            total_pipeline_ms=self._mean_ms(self._frame_times),
            memory_mb=self._memory_mb(),
        )

    def warn_if_slow(self, threshold_ms: float = 50.0) -> bool:
        """
        Return True and log a warning if the last frame exceeded *threshold_ms*.

        Returns False if the last frame was within budget or no frames have
        been recorded yet.
        """
        if not self._frame_times:
            return False
        last_ms = self._frame_times[-1] * 1_000
        if last_ms > threshold_ms:
            logger.warning(
                "PerformanceMonitor: frame took %.1f ms (threshold %.1f ms)",
                last_ms, threshold_ms,
            )
            return True
        return False

    # ── Internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _mean_ms(buf: Optional[deque]) -> float:
        """Return the mean of *buf* in milliseconds, or 0.0 if empty/None."""
        if not buf:
            return 0.0
        return (sum(buf) / len(buf)) * 1_000

    @staticmethod
    def _memory_mb() -> float:
        """Return current process RSS in MB, or 0.0 if psutil is unavailable."""
        if not _PSUTIL_AVAILABLE:
            return 0.0
        try:
            proc = _psutil.Process(os.getpid())
            return proc.memory_info().rss / (1024 * 1024)
        except Exception:
            logger.debug("PerformanceMonitor: could not read memory", exc_info=True)
            return 0.0
