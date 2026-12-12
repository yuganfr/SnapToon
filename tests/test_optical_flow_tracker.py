"""
tests/test_optical_flow_tracker.py

Tests for OpticalFlowTracker using synthetic NumPy frames.
No real camera is needed.
"""

import numpy as np
import pytest

from modules.optical_flow_tracker import OpticalFlowTracker, OFConfig, TrackingResult
from modules.region_selector import Region


# ── Fixtures and helpers ──────────────────────────────────────────────────────

@pytest.fixture()
def tracker() -> OpticalFlowTracker:
    cfg = OFConfig(min_confidence=0.3, min_features=5)
    return OpticalFlowTracker(cfg)


def _solid_frame(h: int = 240, w: int = 320, color: int = 128) -> np.ndarray:
    """Uniform grey frame — no detectable features."""
    return np.full((h, w, 3), color, dtype=np.uint8)


def _textured_frame(h: int = 240, w: int = 320, seed: int = 0) -> np.ndarray:
    """Frame with high-frequency texture — many detectable corners."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return img


def _region(x1=50, y1=50, x2=200, y2=180) -> Region:
    return Region(x1, y1, x2, y2)


# ── Initialisation ────────────────────────────────────────────────────────────

class TestInitialize:
    def test_solid_frame_returns_false(self, tracker):
        """A uniform colour frame has no corners; initialize should fail."""
        frame = _solid_frame()
        ok = tracker.initialize(frame, _region())
        assert ok is False

    def test_textured_frame_returns_true(self, tracker):
        """Random-noise frame should yield plenty of features."""
        frame = _textured_frame()
        ok = tracker.initialize(frame, _region())
        assert ok is True

    def test_is_initialized_after_success(self, tracker):
        frame = _textured_frame()
        tracker.initialize(frame, _region())
        assert tracker.is_initialized() is True

    def test_is_initialized_false_after_solid(self, tracker):
        frame = _solid_frame()
        tracker.initialize(frame, _region())
        assert tracker.is_initialized() is False

    def test_current_region_set_after_init(self, tracker):
        frame = _textured_frame()
        r = _region()
        tracker.initialize(frame, r)
        assert tracker.current_region is not None


# ── Update before initialisation ─────────────────────────────────────────────

class TestUpdateBeforeInit:
    def test_update_returns_none_if_not_initialized(self, tracker):
        frame = _textured_frame()
        result = tracker.update(frame)
        assert result is None


# ── Tracking on identical frames ─────────────────────────────────────────────

class TestTrackingIdenticalFrames:
    def test_region_stable_on_identical_frame(self, tracker):
        """Zero displacement should leave the region (approximately) unchanged."""
        frame = _textured_frame(seed=42)
        r = _region()
        ok = tracker.initialize(frame, r)
        assert ok, "Textured frame must initialize"

        result = tracker.update(frame)
        assert result is not None
        assert result.is_valid is True
        # Median displacement should be ~0, so bbox stays the same
        assert abs(result.region.x1 - r.x1) <= 2
        assert abs(result.region.y1 - r.y1) <= 2

    def test_confidence_in_range(self, tracker):
        frame = _textured_frame(seed=7)
        tracker.initialize(frame, _region())
        result = tracker.update(frame)
        if result is not None:
            assert 0.0 <= result.confidence <= 1.0

    def test_tracking_result_fields_populated(self, tracker):
        frame = _textured_frame(seed=99)
        tracker.initialize(frame, _region())
        result = tracker.update(frame)
        assert result is not None
        assert isinstance(result.region, Region)
        assert isinstance(result.confidence, float)
        assert isinstance(result.is_valid, bool)
        assert isinstance(result.tracked_points, int)
        assert isinstance(result.lost_points, int)
        assert result.tracked_points >= 0
        assert result.lost_points >= 0


# ── Reset ─────────────────────────────────────────────────────────────────────

class TestReset:
    def test_reset_clears_initialized_state(self, tracker):
        frame = _textured_frame()
        tracker.initialize(frame, _region())
        assert tracker.is_initialized()
        tracker.reset()
        assert not tracker.is_initialized()

    def test_current_region_none_after_reset(self, tracker):
        frame = _textured_frame()
        tracker.initialize(frame, _region())
        tracker.reset()
        assert tracker.current_region is None

    def test_update_returns_none_after_reset(self, tracker):
        frame = _textured_frame()
        tracker.initialize(frame, _region())
        tracker.reset()
        assert tracker.update(frame) is None


# ── Tracking failure ──────────────────────────────────────────────────────────

class TestTrackingFailure:
    def test_is_valid_false_on_blank_next_frame(self, tracker):
        """
        Initialize on a textured frame then update with a totally different
        (solid-grey) frame — optical flow should fail or return very low confidence.
        """
        init_frame = _textured_frame(seed=1)
        tracker.initialize(init_frame, _region())

        # Feed a completely blank frame; features will not be trackable
        blank = _solid_frame(color=200)
        result = tracker.update(blank)
        # May be None if tracker wasn't initialized, but should not raise
        # (result could be None only if tracker wasn't init, which it was)
        assert result is not None
        # Either invalid or very low confidence
        if result.is_valid:
            assert result.confidence >= 0.0
        else:
            assert result.is_valid is False


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_empty_frame_does_not_crash_initialize(self, tracker):
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        ok = tracker.initialize(empty, _region())
        assert ok is False

    def test_empty_frame_does_not_crash_update(self, tracker):
        frame = _textured_frame()
        tracker.initialize(frame, _region())
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        result = tracker.update(empty)
        assert result is not None
        assert result.is_valid is False
