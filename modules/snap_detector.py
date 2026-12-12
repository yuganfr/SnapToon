"""
modules/snap_detector.py — Vision-based finger-snap gesture detector.

The detector uses a 4-state machine:
  IDLE → ARMED (fingers approach) → FIRED (fingers separate rapidly)
       → COOLDOWN → IDLE

It analyses the Euclidean distance between thumb-tip and middle-finger-tip
in normalised frame coordinates, plus the speed of separation.
"""

import logging
import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from config.settings import (
    SNAP_PROXIMITY_THRESHOLD,
    SNAP_MIN_MOVEMENT,
    SNAP_GESTURE_WINDOW,
    SNAP_COOLDOWN,
)
from modules.hand_tracker import HandLandmarks

logger = logging.getLogger(__name__)


class _DetectorState(Enum):
    IDLE = auto()
    ARMED = auto()
    FIRED = auto()
    COOLDOWN = auto()


@dataclass
class SnapEvent:
    """Represents one validated snap gesture event."""
    timestamp: float      # time.perf_counter() value at detection
    confidence: float     # 0–1 quality estimate


class SnapDetector:
    """
    Detects a snap-like gesture from a stream of HandLandmarks.

    Call update() on every frame with current landmarks and a monotonic timestamp.
    It returns a SnapEvent exactly once per snap, then stays silent for the
    cooldown period.
    """

    def __init__(
        self,
        proximity_threshold: float = SNAP_PROXIMITY_THRESHOLD,
        min_movement: float = SNAP_MIN_MOVEMENT,
        gesture_window: float = SNAP_GESTURE_WINDOW,
        cooldown: float = SNAP_COOLDOWN,
    ) -> None:
        self._proximity_threshold = proximity_threshold
        self._min_movement = min_movement
        self._gesture_window = gesture_window
        self._cooldown = cooldown

        self._state = _DetectorState.IDLE
        self._arm_time: float = 0.0
        self._arm_distance: float = 0.0
        self._cooldown_start: float = 0.0
        self._last_distance: float = 1.0

    # ── Public API ────────────────────────────────────────────────────────────

    def update(
        self,
        landmarks: Optional[HandLandmarks],
        timestamp: float,
    ) -> Optional[SnapEvent]:
        """
        Process one frame of landmarks.

        Parameters
        ----------
        landmarks : HandLandmarks | None
            Current hand landmarks, or None if hand is not detected.
        timestamp : float
            Monotonic time (e.g. time.perf_counter()).

        Returns
        -------
        SnapEvent | None
            A SnapEvent on the frame the gesture fires; None otherwise.
        """
        if landmarks is None:
            self._handle_no_hand()
            return None

        distance = self._finger_distance(landmarks)

        result = self._step(distance, timestamp)

        self._last_distance = distance
        return result

    def reset(self) -> None:
        """Return to IDLE unconditionally (e.g. on application reset)."""
        self._state = _DetectorState.IDLE
        self._last_distance = 1.0
        logger.debug("SnapDetector reset to IDLE")

    @property
    def state_name(self) -> str:
        return self._state.name

    # ── State machine ─────────────────────────────────────────────────────────

    def _step(self, distance: float, now: float) -> Optional[SnapEvent]:
        state = self._state

        # ── COOLDOWN → IDLE transition ─────────────────────────────────────
        if state == _DetectorState.COOLDOWN:
            if now - self._cooldown_start >= self._cooldown:
                self._state = _DetectorState.IDLE
                state = _DetectorState.IDLE   # fall through to IDLE logic below
                logger.debug("Cooldown over; back to IDLE")
            else:
                return None

        # ── IDLE → ARMED ──────────────────────────────────────────────────
        if state == _DetectorState.IDLE:
            if distance < self._proximity_threshold:
                self._state = _DetectorState.ARMED
                self._arm_time = now
                self._arm_distance = distance
                logger.debug("Detector ARMED at distance=%.3f", distance)
            return None

        # ── ARMED ─────────────────────────────────────────────────────────
        if state == _DetectorState.ARMED:
            # Timeout: if fingers stay together too long without releasing, reset
            if now - self._arm_time > self._gesture_window:
                self._state = _DetectorState.IDLE
                logger.debug("Gesture window expired; back to IDLE")
                return None

            # Still together — wait for release
            if distance < self._proximity_threshold:
                return None

            # Fingers have separated
            movement = distance - self._arm_distance
            if movement >= self._min_movement:
                confidence = self._compute_confidence(movement, now - self._arm_time)
                self._state = _DetectorState.COOLDOWN
                self._cooldown_start = now
                logger.info(
                    "Snap FIRED: movement=%.3f, elapsed=%.3fs, confidence=%.2f",
                    movement, now - self._arm_time, confidence,
                )
                return SnapEvent(timestamp=now, confidence=confidence)
            else:
                # Separation too small — back to idle
                self._state = _DetectorState.IDLE
                logger.debug("Separation %.3f too small; back to IDLE", movement)
            return None

        return None

    def _handle_no_hand(self) -> None:
        """When the hand disappears, reset ARMED state to avoid phantom triggers."""
        if self._state == _DetectorState.ARMED:
            self._state = _DetectorState.IDLE
            logger.debug("Hand lost while ARMED; reset to IDLE")

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _finger_distance(landmarks: HandLandmarks) -> float:
        dx = landmarks.thumb_tip[0] - landmarks.middle_tip[0]
        dy = landmarks.thumb_tip[1] - landmarks.middle_tip[1]
        return math.sqrt(dx * dx + dy * dy)

    def _compute_confidence(self, movement: float, elapsed: float) -> float:
        """
        Heuristic confidence score in [0, 1].
        Faster, larger movements score higher.
        """
        speed_score = min(1.0, movement / (self._min_movement * 4))
        # Shorter elapsed time = snappier movement = higher score
        time_score = max(0.0, 1.0 - elapsed / self._gesture_window)
        return round((speed_score + time_score) / 2.0, 3)
