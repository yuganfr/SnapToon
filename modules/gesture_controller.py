"""
modules/gesture_controller.py — Pinch-based gesture region selection (V2).

PinchSelector watches the distance between thumb_tip and index_tip (NOT middle_tip,
which is reserved for the snap detector) and uses a 5-state machine to let the
user draw a rectangular region by pinching, dragging, and releasing.

State machine
─────────────
  IDLE
    → APPROACHING   when thumb-index dist < PINCH_PROXIMITY_THRESHOLD
  APPROACHING
    → IDLE          when dist ≥ PINCH_PROXIMITY_THRESHOLD (finger separated again)
    → PINCHED       after PINCH_CONFIRMATION_FRAMES consecutive approaching frames
  PINCHED
    → SELECTING     immediately (anchor point locked to index_tip at this moment)
  SELECTING
    → CONFIRMED     when dist > PINCH_RELEASE_THRESHOLD (pinch released)
  CONFIRMED
    → IDLE          after one frame (emits Region on this transition)

  any state → IDLE  when landmarks is None (hand loss) or during cooldown
"""

import logging
import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from config.settings import (
    FRAME_WIDTH,
    FRAME_HEIGHT,
    MIN_REGION_AREA,
    PINCH_PROXIMITY_THRESHOLD,
    PINCH_RELEASE_THRESHOLD,
    PINCH_CONFIRMATION_FRAMES,
    PINCH_COOLDOWN,
)
from modules.hand_tracker import HandLandmarks
from modules.region_selector import Region

logger = logging.getLogger(__name__)


class _PinchState(Enum):
    IDLE = auto()
    APPROACHING = auto()
    PINCHED = auto()
    SELECTING = auto()
    CONFIRMED = auto()


@dataclass
class GestureRegion:
    """In-progress gesture region in normalised coordinates."""
    anchor: tuple[float, float]    # corner where the pinch was confirmed
    current: tuple[float, float]   # current index_tip position


class PinchSelector:
    """
    Detects a pinch-drag-release gesture and converts it into a pixel Region.

    Parameters
    ----------
    frame_w, frame_h : int
        Frame dimensions for coordinate conversion.
    min_area : int
        Minimum pixel area for the resulting Region to be accepted.
    config : dict | None
        Optional overrides for threshold constants (keys: proximity_threshold,
        release_threshold, confirmation_frames, cooldown).  Used by tests.
    """

    def __init__(
        self,
        frame_w: int = FRAME_WIDTH,
        frame_h: int = FRAME_HEIGHT,
        min_area: int = MIN_REGION_AREA,
        config: Optional[dict] = None,
    ) -> None:
        cfg = config or {}
        self._frame_w = frame_w
        self._frame_h = frame_h
        self._min_area = min_area

        self._proximity_threshold: float = cfg.get(
            "proximity_threshold", PINCH_PROXIMITY_THRESHOLD
        )
        self._release_threshold: float = cfg.get(
            "release_threshold", PINCH_RELEASE_THRESHOLD
        )
        self._confirmation_frames: int = cfg.get(
            "confirmation_frames", PINCH_CONFIRMATION_FRAMES
        )
        self._cooldown: float = cfg.get("cooldown", PINCH_COOLDOWN)

        self._state = _PinchState.IDLE
        self._consecutive_approaching: int = 0
        self._gesture_region: Optional[GestureRegion] = None
        self._cooldown_until: float = 0.0

        logger.info(
            "PinchSelector initialised (prox=%.3f, rel=%.3f, conf=%d, cd=%.2f)",
            self._proximity_threshold,
            self._release_threshold,
            self._confirmation_frames,
            self._cooldown,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def update(
        self, landmarks: Optional[HandLandmarks], timestamp: float
    ) -> Optional[Region]:
        """
        Process one frame.

        Returns a Region (pixel coords) only on the CONFIRMED → IDLE transition.
        Returns None every other frame.
        """
        # Hand lost → hard reset
        if landmarks is None:
            if self._state != _PinchState.IDLE:
                logger.debug("Hand lost; PinchSelector reset to IDLE")
                self._reset_to_idle()
            return None

        # Cooldown check
        if timestamp < self._cooldown_until:
            if self._state != _PinchState.IDLE:
                self._reset_to_idle()
            return None

        dist = self._pinch_distance(landmarks)

        return self._step(landmarks, dist, timestamp)

    def get_preview(self) -> Optional[Region]:
        """
        Return the in-progress gesture region in pixel coordinates.
        Returns None when not in SELECTING state.
        """
        if self._state != _PinchState.SELECTING or self._gesture_region is None:
            return None
        return self._to_pixel_region(
            self._gesture_region.anchor, self._gesture_region.current
        )

    @property
    def state_name(self) -> str:
        return self._state.name

    def reset(self) -> None:
        """Hard reset to IDLE (e.g. on application reset)."""
        self._reset_to_idle()
        self._cooldown_until = 0.0
        logger.debug("PinchSelector hard reset")

    # ── State machine ─────────────────────────────────────────────────────────

    def _step(
        self, landmarks: HandLandmarks, dist: float, now: float
    ) -> Optional[Region]:
        state = self._state

        if state == _PinchState.IDLE:
            if dist < self._proximity_threshold:
                self._state = _PinchState.APPROACHING
                self._consecutive_approaching = 1
                logger.debug("PinchSelector: IDLE → APPROACHING (dist=%.3f)", dist)
            return None

        if state == _PinchState.APPROACHING:
            if dist >= self._proximity_threshold:
                # Finger separated — reset counter, go back to IDLE
                self._consecutive_approaching = 0
                self._state = _PinchState.IDLE
                logger.debug(
                    "PinchSelector: APPROACHING → IDLE (dist=%.3f separated)", dist
                )
                return None

            self._consecutive_approaching += 1
            if self._consecutive_approaching >= self._confirmation_frames:
                self._state = _PinchState.PINCHED
                logger.debug(
                    "PinchSelector: APPROACHING → PINCHED (frames=%d)",
                    self._consecutive_approaching,
                )
            return None

        if state == _PinchState.PINCHED:
            # Lock anchor and move to SELECTING
            anchor = landmarks.index_tip
            self._gesture_region = GestureRegion(anchor=anchor, current=anchor)
            self._state = _PinchState.SELECTING
            logger.debug(
                "PinchSelector: PINCHED → SELECTING (anchor=%.3f,%.3f)", *anchor
            )
            return None

        if state == _PinchState.SELECTING:
            # Update current position
            if self._gesture_region is not None:
                self._gesture_region.current = landmarks.index_tip

            if dist > self._release_threshold:
                self._state = _PinchState.CONFIRMED
                logger.debug(
                    "PinchSelector: SELECTING → CONFIRMED (dist=%.3f)", dist
                )
            return None

        if state == _PinchState.CONFIRMED:
            # Emit the region, then reset
            region = None
            if self._gesture_region is not None:
                region = self._to_pixel_region(
                    self._gesture_region.anchor, self._gesture_region.current
                )
                if region is not None:
                    logger.info("PinchSelector emitting region: %s", region)
                else:
                    logger.info("PinchSelector: region too small, discarded")

            self._cooldown_until = now + self._cooldown
            self._reset_to_idle()
            return region   # None if area was too small

        return None

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _reset_to_idle(self) -> None:
        self._state = _PinchState.IDLE
        self._consecutive_approaching = 0
        self._gesture_region = None

    @staticmethod
    def _pinch_distance(landmarks: HandLandmarks) -> float:
        """Euclidean distance between thumb_tip and index_tip (normalised coords)."""
        dx = landmarks.thumb_tip[0] - landmarks.index_tip[0]
        dy = landmarks.thumb_tip[1] - landmarks.index_tip[1]
        return math.sqrt(dx * dx + dy * dy)

    def _to_pixel_region(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
    ) -> Optional[Region]:
        """
        Convert two normalised points to a clamped pixel Region.
        Returns None if the resulting area is below min_area.
        """
        x1 = int(min(p1[0], p2[0]) * self._frame_w)
        y1 = int(min(p1[1], p2[1]) * self._frame_h)
        x2 = int(max(p1[0], p2[0]) * self._frame_w)
        y2 = int(max(p1[1], p2[1]) * self._frame_h)

        # Clamp to frame
        x1 = max(0, min(x1, self._frame_w - 1))
        y1 = max(0, min(y1, self._frame_h - 1))
        x2 = max(0, min(x2, self._frame_w - 1))
        y2 = max(0, min(y2, self._frame_h - 1))

        region = Region(x1, y1, x2, y2)
        if region.area < self._min_area:
            logger.debug(
                "Gesture region too small: %d < %d", region.area, self._min_area
            )
            return None
        return region
