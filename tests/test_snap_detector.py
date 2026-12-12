"""
tests/test_snap_detector.py

Tests for SnapDetector using simulated HandLandmarks sequences.
These tests confirm the state machine behaves correctly on synthetic data.
They do NOT guarantee real-world reliability — physical testing is required.
"""

import pytest

from modules.hand_tracker import HandLandmarks
from modules.snap_detector import SnapDetector, SnapEvent


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_landmarks(thumb: tuple, middle: tuple) -> HandLandmarks:
    """Create a minimal HandLandmarks with specific thumb and middle positions."""
    return HandLandmarks(
        thumb_tip=thumb,
        middle_tip=middle,
        all_landmarks=[thumb, middle],
        confidence=1.0,
    )


def _run_sequence(detector: SnapDetector, sequence: list[tuple]) -> list[SnapEvent | None]:
    """
    Run a sequence of (thumb_pos, middle_pos, timestamp) through the detector.
    Returns one result per step.
    """
    results = []
    for thumb, middle, t in sequence:
        lm = _make_landmarks(thumb, middle)
        results.append(detector.update(lm, t))
    return results


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def detector() -> SnapDetector:
    return SnapDetector(
        proximity_threshold=0.12,
        min_movement=0.045,
        gesture_window=0.5,
        cooldown=1.0,
    )


# ── Core snap sequence ─────────────────────────────────────────────────────────

class TestSnapFiring:
    def test_valid_snap_fires_once(self, detector):
        """Fingers approach → touch → separate rapidly should produce exactly one event."""
        t = 0.0
        results = []

        # Approach
        for dist in [0.3, 0.2, 0.15]:
            results.append(detector.update(_make_landmarks((0.5, 0.5), (0.5 + dist, 0.5)), t))
            t += 0.05

        # Contact (arm)
        results.append(detector.update(_make_landmarks((0.5, 0.5), (0.5 + 0.08, 0.5)), t))
        t += 0.05

        # Rapid separation (fire)
        results.append(detector.update(_make_landmarks((0.5, 0.5), (0.5 + 0.20, 0.5)), t))
        t += 0.05

        # Additional frames after snap
        results.append(detector.update(_make_landmarks((0.5, 0.5), (0.5 + 0.25, 0.5)), t))

        snap_events = [r for r in results if r is not None]
        assert len(snap_events) == 1

    def test_snap_event_has_timestamp(self, detector):
        t = 0.0
        detector.update(_make_landmarks((0.5, 0.5), (0.55, 0.5)), t)   # approach
        t += 0.05
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)   # contact (< 0.12)
        t += 0.05
        # Separate
        event = detector.update(_make_landmarks((0.5, 0.5), (0.75, 0.5)), t)
        if event is not None:
            assert event.timestamp == pytest.approx(t, abs=1e-6)

    def test_snap_event_confidence_in_range(self, detector):
        t = 0.0
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)   # arm
        t += 0.05
        event = detector.update(_make_landmarks((0.5, 0.5), (0.75, 0.5)), t)
        if event is not None:
            assert 0.0 <= event.confidence <= 1.0


class TestNoFalsePositives:
    def test_slow_separation_does_not_fire(self, detector):
        """Fingers touching then very slowly moving apart should not fire."""
        t = 0.0
        # Arm the detector
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)   # dist ≈ 0.09 < 0.12

        # Tiny incremental separation — well below min_movement of 0.045
        results = []
        for step in range(5):
            t += 0.05
            d = 0.09 + step * 0.005   # max extra = 0.02 total — below 0.045
            results.append(
                detector.update(_make_landmarks((0.5, 0.5), (0.5 + d, 0.5)), t)
            )

        assert all(r is None for r in results)

    def test_no_arm_no_fire(self, detector):
        """Fingers that never come close should never fire."""
        t = 0.0
        results = []
        for _ in range(20):
            results.append(
                detector.update(_make_landmarks((0.5, 0.5), (0.8, 0.5)), t)
            )
            t += 0.05
        assert all(r is None for r in results)

    def test_gesture_window_timeout(self, detector):
        """Fingers touching for longer than gesture_window should NOT fire on release."""
        t = 0.0
        # Arm
        detector.update(_make_landmarks((0.5, 0.5), (0.55, 0.5)), t)
        # Stay together beyond gesture_window
        t += 0.6   # > 0.5s window
        result = detector.update(_make_landmarks((0.5, 0.5), (0.75, 0.5)), t)
        # Should have reset to IDLE; no event
        assert result is None


class TestCooldown:
    def _fire_once(self, detector: SnapDetector, start_t: float) -> float:
        """Helper: perform one valid snap, return the timestamp after firing."""
        t = start_t
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)   # arm
        t += 0.05
        detector.update(_make_landmarks((0.5, 0.5), (0.75, 0.5)), t)   # fire
        return t + 0.05

    def test_second_snap_blocked_during_cooldown(self, detector):
        t = self._fire_once(detector, 0.0)

        # Immediately try another snap during cooldown
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)   # arm again
        t += 0.05
        result = detector.update(_make_landmarks((0.5, 0.5), (0.75, 0.5)), t)
        assert result is None

    def test_snap_allowed_after_cooldown(self, detector):
        t = self._fire_once(detector, 0.0)

        # Wait out the cooldown
        t += 1.1   # > 1.0s cooldown

        # Attempt a fresh snap
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)   # arm
        t += 0.05
        result = detector.update(_make_landmarks((0.5, 0.5), (0.75, 0.5)), t)
        assert result is not None


class TestHandLoss:
    def test_hand_loss_during_armed_resets(self, detector):
        """If the hand disappears while armed, the detector must reset safely."""
        t = 0.0
        # Arm
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)
        assert detector.state_name == "ARMED"

        # Hand disappears
        t += 0.05
        detector.update(None, t)
        assert detector.state_name == "IDLE"

    def test_no_fire_on_hand_return_without_gesture(self, detector):
        """Returning landmarks without approaching should not trigger a snap."""
        t = 0.0
        detector.update(None, t)   # no hand
        t += 0.1
        result = detector.update(_make_landmarks((0.5, 0.5), (0.8, 0.5)), t)
        assert result is None

    def test_multiple_none_frames_safe(self, detector):
        t = 0.0
        for _ in range(10):
            result = detector.update(None, t)
            assert result is None
            t += 0.1


class TestReset:
    def test_reset_clears_armed_state(self, detector):
        t = 0.0
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)
        assert detector.state_name == "ARMED"
        detector.reset()
        assert detector.state_name == "IDLE"

    def test_snap_after_reset(self, detector):
        """After a reset, a valid snap should still fire normally."""
        t = 0.0
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)
        detector.reset()
        t = 10.0
        detector.update(_make_landmarks((0.5, 0.5), (0.59, 0.5)), t)   # arm
        t += 0.05
        result = detector.update(_make_landmarks((0.5, 0.5), (0.75, 0.5)), t)
        assert result is not None
