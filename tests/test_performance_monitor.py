"""
tests/test_performance_monitor.py

Tests for PerformanceMonitor.
"""

import time

import pytest

from modules.performance_monitor import PerformanceMonitor, PerformanceSnapshot


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def monitor() -> PerformanceMonitor:
    return PerformanceMonitor(window=10)


def _run_frames(monitor: PerformanceMonitor, n: int, sleep_s: float = 0.0) -> None:
    """Run *n* complete begin/end_frame cycles, optionally sleeping inside each."""
    for _ in range(n):
        monitor.begin_frame()
        if sleep_s > 0:
            time.sleep(sleep_s)
        monitor.end_frame()


# ── fps() ─────────────────────────────────────────────────────────────────────

class TestFps:
    def test_fps_returns_float(self, monitor):
        assert isinstance(monitor.fps(), float)

    def test_fps_zero_before_frames(self, monitor):
        assert monitor.fps() == 0.0

    def test_fps_zero_after_one_frame(self, monitor):
        """Need at least two frame-start timestamps to compute FPS."""
        _run_frames(monitor, 1)
        assert monitor.fps() == 0.0

    def test_fps_positive_after_multiple_frames(self, monitor):
        _run_frames(monitor, 5, sleep_s=0.005)
        fps = monitor.fps()
        assert fps > 0.0

    def test_fps_is_reasonable(self, monitor):
        """Running 10 frames with ~5 ms each should produce ~200 FPS (±big margin)."""
        _run_frames(monitor, 10, sleep_s=0.005)
        fps = monitor.fps()
        # Very loose bounds to avoid flakiness on slow CI machines
        assert 10 < fps < 10_000


# ── snapshot() ───────────────────────────────────────────────────────────────

class TestSnapshot:
    def test_snapshot_returns_performance_snapshot(self, monitor):
        snap = monitor.snapshot()
        assert isinstance(snap, PerformanceSnapshot)

    def test_snapshot_before_frames(self, monitor):
        snap = monitor.snapshot()
        assert snap.fps == 0.0
        assert snap.frame_time_ms == 0.0
        assert snap.memory_mb >= 0.0

    def test_snapshot_after_frames(self, monitor):
        _run_frames(monitor, 5, sleep_s=0.005)
        snap = monitor.snapshot()
        assert snap.fps > 0.0
        assert snap.frame_time_ms > 0.0
        assert snap.total_pipeline_ms > 0.0

    def test_memory_mb_non_negative(self, monitor):
        snap = monitor.snapshot()
        assert snap.memory_mb >= 0.0


# ── begin_frame / end_frame cycle ────────────────────────────────────────────

class TestFrameCycle:
    def test_single_cycle_does_not_raise(self, monitor):
        monitor.begin_frame()
        monitor.end_frame()

    def test_multiple_cycles_do_not_raise(self, monitor):
        for _ in range(20):
            monitor.begin_frame()
            monitor.end_frame()

    def test_end_frame_before_begin_frame_does_not_raise(self, monitor):
        """Calling end_frame without begin_frame must not raise."""
        monitor.end_frame()   # graceful no-op

    def test_frame_time_recorded(self, monitor):
        monitor.begin_frame()
        time.sleep(0.01)
        monitor.end_frame()
        snap = monitor.snapshot()
        # At least 10 ms, with generous upper bound
        assert snap.frame_time_ms >= 5.0


# ── end_section ───────────────────────────────────────────────────────────────

class TestEndSection:
    def test_begin_section_end_section_cycle(self, monitor):
        monitor.begin_frame()
        time.sleep(0.005)
        monitor.end_section("tracker")
        time.sleep(0.005)
        monitor.end_section("cartoon")
        monitor.end_frame()
        snap = monitor.snapshot()
        assert snap.tracker_time_ms >= 0.0
        assert snap.cartoon_time_ms >= 0.0

    def test_end_section_before_begin_frame_does_not_raise(self, monitor):
        monitor.end_section("tracker")   # graceful no-op

    def test_section_times_non_negative(self, monitor):
        for _ in range(3):
            monitor.begin_frame()
            monitor.end_section("tracker")
            monitor.end_section("cartoon")
            monitor.end_frame()
        snap = monitor.snapshot()
        assert snap.tracker_time_ms >= 0.0
        assert snap.cartoon_time_ms >= 0.0

    def test_unknown_section_does_not_crash(self, monitor):
        monitor.begin_frame()
        monitor.end_section("some_unknown_section")
        monitor.end_frame()


# ── Warm-up: stable FPS after window fill ────────────────────────────────────

class TestFpsStability:
    def test_fps_stabilises_after_window_fill(self):
        """After filling the rolling window, FPS should not vary wildly."""
        mon = PerformanceMonitor(window=10)
        # Run enough frames to fill the window
        _run_frames(mon, 15, sleep_s=0.005)
        fps1 = mon.fps()
        _run_frames(mon, 5, sleep_s=0.005)
        fps2 = mon.fps()
        # Both readings should be in the same ballpark
        assert fps1 > 0.0
        assert fps2 > 0.0
        ratio = max(fps1, fps2) / min(fps1, fps2)
        assert ratio < 5.0, f"FPS changed too much: {fps1:.1f} → {fps2:.1f}"


# ── warn_if_slow ──────────────────────────────────────────────────────────────

class TestWarnIfSlow:
    def test_returns_false_on_fast_frames(self, monitor):
        monitor.begin_frame()
        # No sleep — sub-millisecond frame
        monitor.end_frame()
        # Threshold 50 ms; last frame was essentially 0 ms
        result = monitor.warn_if_slow(threshold_ms=50.0)
        assert result is False

    def test_returns_true_on_slow_frame(self, monitor):
        monitor.begin_frame()
        time.sleep(0.07)   # 70 ms — over the 50 ms threshold
        monitor.end_frame()
        result = monitor.warn_if_slow(threshold_ms=50.0)
        assert result is True

    def test_returns_false_before_any_frame(self, monitor):
        """No data yet — should not falsely warn."""
        assert monitor.warn_if_slow(threshold_ms=0.0) is False

    def test_custom_threshold(self, monitor):
        monitor.begin_frame()
        time.sleep(0.02)   # 20 ms
        monitor.end_frame()
        # Threshold well above 20 ms → not slow
        assert monitor.warn_if_slow(threshold_ms=100.0) is False
        # Threshold well below 20 ms → slow
        assert monitor.warn_if_slow(threshold_ms=1.0) is True
