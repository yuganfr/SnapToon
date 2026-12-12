"""
tests/test_landmark_smoother.py

Unit tests for LandmarkSmoother (EMA smoothing of HandLandmarks).
"""

import math
import pytest

from modules.hand_tracker import HandLandmarks
from modules.landmark_smoother import LandmarkSmoother


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_landmarks(
    thumb: tuple[float, float] = (0.5, 0.5),
    middle: tuple[float, float] = (0.6, 0.6),
    index: tuple[float, float] = (0.4, 0.4),
    all_lm: list | None = None,
    confidence: float = 1.0,
) -> HandLandmarks:
    if all_lm is None:
        all_lm = [thumb, index, middle]
    return HandLandmarks(
        thumb_tip=thumb,
        middle_tip=middle,
        index_tip=index,
        all_landmarks=all_lm,
        confidence=confidence,
    )


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def smoother() -> LandmarkSmoother:
    return LandmarkSmoother(alpha=0.4)


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestNoneInput:
    def test_none_returns_none(self, smoother):
        assert smoother.smooth(None) is None

    def test_multiple_none_frames_all_return_none(self, smoother):
        for _ in range(5):
            assert smoother.smooth(None) is None

    def test_none_does_not_corrupt_state(self, smoother):
        """None frames followed by a valid frame should still initialise normally."""
        for _ in range(3):
            smoother.smooth(None)
        lm = _make_landmarks()
        result = smoother.smooth(lm)
        # First valid call after Nones: returns the value unchanged
        assert result is not None
        assert result.thumb_tip == lm.thumb_tip


class TestFirstValidInput:
    def test_first_input_returns_something(self, smoother):
        lm = _make_landmarks()
        result = smoother.smooth(lm)
        assert result is not None

    def test_first_input_returns_same_values(self, smoother):
        """On first call the result should match the input (no smoothing yet)."""
        lm = _make_landmarks(thumb=(0.3, 0.7), middle=(0.8, 0.2), index=(0.1, 0.9))
        result = smoother.smooth(lm)
        assert result.thumb_tip == pytest.approx(lm.thumb_tip)
        assert result.middle_tip == pytest.approx(lm.middle_tip)
        assert result.index_tip == pytest.approx(lm.index_tip)

    def test_first_input_does_not_mutate_input(self, smoother):
        lm = _make_landmarks(thumb=(0.3, 0.7))
        original_thumb = lm.thumb_tip
        smoother.smooth(lm)
        assert lm.thumb_tip == original_thumb


class TestSmoothing:
    def test_second_input_is_between_first_and_second(self, smoother):
        """EMA result must lie strictly between previous and new value for alpha in (0,1)."""
        lm1 = _make_landmarks(thumb=(0.0, 0.0))
        lm2 = _make_landmarks(thumb=(1.0, 1.0))
        smoother.smooth(lm1)
        result = smoother.smooth(lm2)
        assert result is not None
        # For alpha=0.4: smoothed = 0.4*1.0 + 0.6*0.0 = 0.4
        assert result.thumb_tip[0] == pytest.approx(0.4, abs=1e-9)
        assert result.thumb_tip[1] == pytest.approx(0.4, abs=1e-9)

    def test_smoothed_value_strictly_between_old_and_new(self, smoother):
        lm1 = _make_landmarks(thumb=(0.2, 0.3))
        lm2 = _make_landmarks(thumb=(0.8, 0.9))
        smoother.smooth(lm1)
        result = smoother.smooth(lm2)
        assert result is not None
        # Smoothed x must be strictly between 0.2 and 0.8
        assert 0.2 < result.thumb_tip[0] < 0.8
        assert 0.3 < result.thumb_tip[1] < 0.9

    def test_index_tip_is_smoothed(self, smoother):
        lm1 = _make_landmarks(index=(0.0, 0.0))
        lm2 = _make_landmarks(index=(1.0, 1.0))
        smoother.smooth(lm1)
        result = smoother.smooth(lm2)
        assert result is not None
        assert result.index_tip[0] == pytest.approx(0.4, abs=1e-9)

    def test_middle_tip_is_smoothed(self, smoother):
        lm1 = _make_landmarks(middle=(0.0, 0.0))
        lm2 = _make_landmarks(middle=(1.0, 1.0))
        smoother.smooth(lm1)
        result = smoother.smooth(lm2)
        assert result is not None
        assert result.middle_tip[0] == pytest.approx(0.4, abs=1e-9)

    def test_all_landmarks_are_smoothed(self, smoother):
        all1 = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
        all2 = [(1.0, 1.0), (1.0, 1.0), (1.0, 1.0)]
        lm1 = _make_landmarks(all_lm=all1)
        lm2 = _make_landmarks(all_lm=all2)
        smoother.smooth(lm1)
        result = smoother.smooth(lm2)
        assert result is not None
        for x, y in result.all_landmarks:
            assert x == pytest.approx(0.4, abs=1e-9)
            assert y == pytest.approx(0.4, abs=1e-9)

    def test_confidence_is_not_smoothed(self, smoother):
        """Confidence should pass through unchanged from the new input."""
        lm1 = _make_landmarks(confidence=0.5)
        lm2 = _make_landmarks(confidence=0.9)
        smoother.smooth(lm1)
        result = smoother.smooth(lm2)
        assert result.confidence == pytest.approx(0.9)

    def test_multiple_frames_converge(self, smoother):
        """After many identical frames, the smoothed value should converge to that value."""
        lm_start = _make_landmarks(thumb=(0.0, 0.0))
        smoother.smooth(lm_start)
        lm_target = _make_landmarks(thumb=(1.0, 1.0))
        result = None
        for _ in range(50):
            result = smoother.smooth(lm_target)
        assert result is not None
        assert result.thumb_tip[0] == pytest.approx(1.0, abs=0.001)


class TestNoMutation:
    def test_input_not_mutated_on_second_call(self, smoother):
        lm1 = _make_landmarks(thumb=(0.2, 0.2))
        lm2 = _make_landmarks(thumb=(0.8, 0.8))
        smoother.smooth(lm1)
        original_thumb = lm2.thumb_tip
        smoother.smooth(lm2)
        assert lm2.thumb_tip == original_thumb

    def test_input_all_landmarks_not_mutated(self, smoother):
        all_lm = [(0.1, 0.1), (0.2, 0.2)]
        lm1 = _make_landmarks(all_lm=list(all_lm))
        lm2 = _make_landmarks(all_lm=[(0.9, 0.9), (0.8, 0.8)])
        smoother.smooth(lm1)
        original_all = list(lm2.all_landmarks)
        smoother.smooth(lm2)
        assert lm2.all_landmarks == original_all


class TestNoneAfterValidState:
    def test_none_after_valid_does_not_reset_state(self, smoother):
        """None frames should not corrupt internal state for the next valid frame."""
        lm1 = _make_landmarks(thumb=(0.2, 0.2))
        lm2 = _make_landmarks(thumb=(0.8, 0.8))
        smoother.smooth(lm1)
        # Feed a None — should not reset state
        smoother.smooth(None)
        result = smoother.smooth(lm2)
        assert result is not None
        # State was 0.2; None did not reset; now blend with 0.8
        # alpha=0.4: 0.4*0.8 + 0.6*0.2 = 0.32 + 0.12 = 0.44
        assert result.thumb_tip[0] == pytest.approx(0.44, abs=1e-9)


class TestAlphaEdgeCases:
    def test_alpha_one_no_smoothing(self):
        """alpha=1.0 means every output equals the raw input."""
        s = LandmarkSmoother(alpha=1.0)
        lm1 = _make_landmarks(thumb=(0.1, 0.1))
        lm2 = _make_landmarks(thumb=(0.9, 0.9))
        s.smooth(lm1)
        result = s.smooth(lm2)
        assert result.thumb_tip == pytest.approx((0.9, 0.9))

    def test_alpha_zero_no_update(self):
        """alpha=0.0 means the state never updates after initialisation."""
        s = LandmarkSmoother(alpha=0.0)
        lm1 = _make_landmarks(thumb=(0.1, 0.1))
        lm2 = _make_landmarks(thumb=(0.9, 0.9))
        s.smooth(lm1)
        result = s.smooth(lm2)
        # 0*0.9 + 1*0.1 = 0.1 (no update)
        assert result.thumb_tip == pytest.approx((0.1, 0.1))

    def test_invalid_alpha_raises(self):
        with pytest.raises(ValueError):
            LandmarkSmoother(alpha=1.5)
        with pytest.raises(ValueError):
            LandmarkSmoother(alpha=-0.1)


class TestReset:
    def test_reset_clears_state(self, smoother):
        lm = _make_landmarks(thumb=(0.5, 0.5))
        smoother.smooth(lm)
        smoother.reset()
        # After reset, next call should behave as first call (return as-is)
        lm_new = _make_landmarks(thumb=(0.9, 0.1))
        result = smoother.smooth(lm_new)
        assert result.thumb_tip == pytest.approx((0.9, 0.1))
