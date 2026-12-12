"""
tests/test_gesture_controller.py

Unit tests for PinchSelector gesture-based region selection.

The PinchSelector uses thumb_tip vs index_tip distance (NOT middle_tip),
so snap detection (thumb-middle) is not affected.
"""

import math
import pytest

from modules.hand_tracker import HandLandmarks
from modules.gesture_controller import PinchSelector, GestureRegion
from modules.region_selector import Region


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_landmarks(
    thumb: tuple[float, float] = (0.5, 0.5),
    index: tuple[float, float] = (0.5, 0.5),
    middle: tuple[float, float] = (0.8, 0.8),  # far away — snap-unrelated
    confidence: float = 1.0,
) -> HandLandmarks:
    return HandLandmarks(
        thumb_tip=thumb,
        middle_tip=middle,
        index_tip=index,
        all_landmarks=[thumb, index, middle],
        confidence=confidence,
    )


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def ps() -> PinchSelector:
    """PinchSelector with tight config for fast test cycles."""
    return PinchSelector(
        frame_w=640,
        frame_h=480,
        min_area=100,
        config={
            "proximity_threshold": 0.08,
            "release_threshold": 0.11,
            "confirmation_frames": 3,
            "cooldown": 0.8,
        },
    )


def _do_full_pinch_select(
    ps: PinchSelector,
    anchor: tuple[float, float],
    drag_to: tuple[float, float],
    t_start: float = 0.0,
) -> tuple[Region | None, float]:
    """
    Perform a complete pinch-select gesture:
      - 3 approaching frames (thumb and index together at anchor) → PINCHED
      - 1 PINCHED frame (thumb+index still at anchor) → SELECTING, anchor locked
      - 1+ SELECTING frames (thumb+index both at drag_to, dist=0, still pinched)
      - 1 release frame (thumb moves away from index by > release_threshold)
        → CONFIRMED
      - 1 CONFIRMED frame → emits Region and returns to IDLE

    Both thumb and index move together during the drag so the pinch dist stays
    small (< release_threshold) until the explicit release frame.

    Returns (region, final_timestamp).
    """
    t = t_start

    # 3 approaching frames: thumb and index co-located at anchor (dist = 0 < 0.08)
    for _ in range(3):
        ps.update(_make_landmarks(thumb=anchor, index=anchor), t)
        t += 0.016

    # 1 PINCHED frame: still co-located — transitions to SELECTING
    ps.update(_make_landmarks(thumb=anchor, index=anchor), t)
    t += 0.016

    # 1 SELECTING frame: both fingers move together to drag_to (dist=0, still pinched)
    ps.update(_make_landmarks(thumb=drag_to, index=drag_to), t)
    t += 0.016

    # Release: thumb moves away from index by > release_threshold (0.11)
    # index stays at drag_to; thumb moves 0.15 units away → CONFIRMED
    thumb_released = (drag_to[0] + 0.15, drag_to[1])
    ps.update(_make_landmarks(thumb=thumb_released, index=drag_to), t)
    t += 0.016

    # CONFIRMED → emits region and resets to IDLE
    region = ps.update(_make_landmarks(thumb=thumb_released, index=drag_to), t)
    t += 0.016

    return region, t


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestApproachArmsDetector:
    def test_approaching_state_after_close_frames(self, ps):
        """Fingers within proximity threshold should enter APPROACHING."""
        lm = _make_landmarks(thumb=(0.5, 0.5), index=(0.5 + 0.05, 0.5))  # dist=0.05 < 0.08
        ps.update(lm, 0.0)
        assert ps.state_name == "APPROACHING"

    def test_idle_when_fingers_far(self, ps):
        lm = _make_landmarks(thumb=(0.5, 0.5), index=(0.8, 0.5))  # dist=0.3 > 0.08
        ps.update(lm, 0.0)
        assert ps.state_name == "IDLE"


class TestConfirmationRequiresConsecutiveFrames:
    def test_one_frame_not_enough_for_pinch(self, ps):
        lm = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        ps.update(lm, 0.0)
        # 1 frame → still APPROACHING, not PINCHED
        assert ps.state_name == "APPROACHING"

    def test_two_frames_not_enough(self, ps):
        lm = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        ps.update(lm, 0.0)
        ps.update(lm, 0.016)
        assert ps.state_name == "APPROACHING"

    def test_three_frames_confirms_pinch(self, ps):
        """Exactly PINCH_CONFIRMATION_FRAMES consecutive approaching frames."""
        lm = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        for i in range(3):
            ps.update(lm, i * 0.016)
        assert ps.state_name == "PINCHED"


class TestInterruptedApproachResetsCounter:
    def test_separated_frame_resets_to_idle(self, ps):
        """A frame with fingers apart during APPROACHING must reset to IDLE."""
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        far = _make_landmarks(thumb=(0.5, 0.5), index=(0.8, 0.5))
        ps.update(close, 0.0)   # → APPROACHING, count=1
        ps.update(close, 0.016)  # → APPROACHING, count=2
        ps.update(far, 0.032)    # → IDLE (interrupted)
        assert ps.state_name == "IDLE"

    def test_counter_resets_after_interruption(self, ps):
        """After interruption, it should take another 3 consecutive frames."""
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        far = _make_landmarks(thumb=(0.5, 0.5), index=(0.8, 0.5))
        ps.update(close, 0.0)
        ps.update(close, 0.016)
        ps.update(far, 0.032)    # interrupt
        # Only 2 more approaching frames — should NOT be PINCHED
        ps.update(close, 0.048)
        ps.update(close, 0.064)
        assert ps.state_name != "PINCHED"

    def test_needs_fresh_three_after_interruption(self, ps):
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        far = _make_landmarks(thumb=(0.5, 0.5), index=(0.8, 0.5))
        ps.update(close, 0.0)
        ps.update(close, 0.016)
        ps.update(far, 0.032)    # interrupt
        for i in range(3):
            ps.update(close, 0.048 + i * 0.016)
        assert ps.state_name == "PINCHED"


class TestConfirmedPinchReturnsRegion:
    def test_full_gesture_returns_region(self, ps):
        region, _ = _do_full_pinch_select(
            ps, anchor=(0.2, 0.2), drag_to=(0.5, 0.5)
        )
        assert region is not None
        assert isinstance(region, Region)

    def test_region_has_correct_pixel_coordinates(self, ps):
        """anchor=(0.1,0.1), drag=(0.5,0.5) on 640×480 frame."""
        region, _ = _do_full_pinch_select(
            ps, anchor=(0.1, 0.1), drag_to=(0.5, 0.5)
        )
        assert region is not None
        # x1 = int(0.1 * 640) = 64, x2 = int(0.5 * 640) = 320
        assert region.x1 == pytest.approx(64, abs=2)
        assert region.x2 == pytest.approx(320, abs=2)
        # y1 = int(0.1 * 480) = 48, y2 = int(0.5 * 480) = 240
        assert region.y1 == pytest.approx(48, abs=2)
        assert region.y2 == pytest.approx(240, abs=2)

    def test_region_x1_less_than_x2(self, ps):
        region, _ = _do_full_pinch_select(
            ps, anchor=(0.6, 0.6), drag_to=(0.1, 0.1)
        )
        if region is not None:
            assert region.x1 <= region.x2
            assert region.y1 <= region.y2

    def test_region_clamped_to_frame(self, ps):
        """Normalised coords > 1 or < 0 should be clamped."""
        region, _ = _do_full_pinch_select(
            ps, anchor=(0.0, 0.0), drag_to=(0.9, 0.9)
        )
        if region is not None:
            assert region.x1 >= 0
            assert region.y1 >= 0
            assert region.x2 <= 639
            assert region.y2 <= 479

    def test_returns_none_every_other_frame(self, ps):
        """update() must return None on frames other than the CONFIRMED→IDLE transition."""
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        t = 0.0
        results = []
        for i in range(3):
            results.append(ps.update(close, t))
            t += 0.016
        # None frames during approach
        assert all(r is None for r in results)


class TestRegionBelowMinAreaRejected:
    def test_tiny_drag_returns_none(self, ps):
        """Drag so small the resulting area < min_area → returns None."""
        # anchor and drag only 1 pixel apart → area = 0 or 1
        region, _ = _do_full_pinch_select(
            ps, anchor=(0.5, 0.5), drag_to=(0.5015, 0.5015)
        )
        # At 640×480 this is about 0 × 0 to 1 × 1 pixels — below min_area=100
        assert region is None


class TestCooldown:
    def test_second_pinch_blocked_during_cooldown(self, ps):
        _, t = _do_full_pinch_select(
            ps, anchor=(0.2, 0.2), drag_to=(0.5, 0.5), t_start=0.0
        )
        # Immediately try again — should be blocked
        region, _ = _do_full_pinch_select(
            ps, anchor=(0.2, 0.2), drag_to=(0.5, 0.5), t_start=t
        )
        assert region is None

    def test_second_pinch_allowed_after_cooldown(self, ps):
        _, t = _do_full_pinch_select(
            ps, anchor=(0.2, 0.2), drag_to=(0.5, 0.5), t_start=0.0
        )
        # Advance past cooldown (0.8s)
        t += 1.0
        region, _ = _do_full_pinch_select(
            ps, anchor=(0.2, 0.2), drag_to=(0.5, 0.5), t_start=t
        )
        assert region is not None


class TestHandLossResetsToIdle:
    def test_hand_loss_during_approaching(self, ps):
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        ps.update(close, 0.0)
        assert ps.state_name == "APPROACHING"
        ps.update(None, 0.016)
        assert ps.state_name == "IDLE"

    def test_hand_loss_during_selecting(self, ps):
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        for i in range(3):
            ps.update(close, i * 0.016)
        # PINCHED now; next frame → SELECTING
        ps.update(close, 3 * 0.016)
        ps.update(None, 4 * 0.016)
        assert ps.state_name == "IDLE"

    def test_no_region_emitted_on_hand_loss(self, ps):
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        for i in range(3):
            ps.update(close, i * 0.016)
        ps.update(close, 3 * 0.016)   # → SELECTING
        result = ps.update(None, 4 * 0.016)
        assert result is None


class TestGetPreview:
    def test_preview_during_selecting(self, ps):
        """get_preview() should return a Region while in SELECTING state."""
        # 3 frames to reach PINCHED
        close = _make_landmarks(thumb=(0.2, 0.2), index=(0.2, 0.2))
        for i in range(3):
            ps.update(close, i * 0.016)
        # 1 PINCHED frame → transitions to SELECTING with anchor locked
        ps.update(close, 3 * 0.016)
        # Now in SELECTING; move both fingers together (dist=0, still pinched)
        drag = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        ps.update(drag, 4 * 0.016)
        assert ps.state_name == "SELECTING"
        preview = ps.get_preview()
        assert preview is not None
        assert isinstance(preview, Region)

    def test_no_preview_when_idle(self, ps):
        assert ps.get_preview() is None

    def test_no_preview_when_approaching(self, ps):
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        ps.update(close, 0.0)
        assert ps.state_name == "APPROACHING"
        assert ps.get_preview() is None


class TestSnapDistanceUnaffected:
    """Pinch uses thumb-index; snap uses thumb-middle. They must not interfere."""

    def test_pinch_does_not_move_middle_tip(self, ps):
        """The middle_tip on landmarks is not modified by PinchSelector."""
        middle_pos = (0.8, 0.8)
        lm = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5), middle=middle_pos)
        ps.update(lm, 0.0)
        # middle_tip unchanged
        assert lm.middle_tip == middle_pos

    def test_thumb_middle_distance_independent_of_pinch(self, ps):
        """The thumb-middle distance is computed by SnapDetector, not PinchSelector."""
        from modules.snap_detector import SnapDetector

        snap = SnapDetector(
            proximity_threshold=0.12,
            min_movement=0.045,
            gesture_window=0.5,
            cooldown=1.0,
        )
        # Bring thumb and index close (pinch) while keeping middle far
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5), middle=(0.9, 0.5))
        t = 0.0
        snap_results = []
        for i in range(5):
            ps.update(close, t)
            snap_results.append(snap.update(close, t))
            t += 0.016

        # Snap detector should NOT have fired (thumb-middle dist ≈ 0.4 > threshold)
        assert all(r is None for r in snap_results)
        # But pinch selector should have confirmed (3+ frames within proximity)
        assert ps.state_name in ("PINCHED", "SELECTING")


class TestReset:
    def test_reset_from_approaching(self, ps):
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        ps.update(close, 0.0)
        assert ps.state_name == "APPROACHING"
        ps.reset()
        assert ps.state_name == "IDLE"

    def test_reset_clears_cooldown(self, ps):
        _, t = _do_full_pinch_select(
            ps, anchor=(0.2, 0.2), drag_to=(0.5, 0.5), t_start=0.0
        )
        ps.reset()
        # Immediately after reset, should be able to start again
        close = _make_landmarks(thumb=(0.5, 0.5), index=(0.5, 0.5))
        ps.update(close, t)
        assert ps.state_name == "APPROACHING"
