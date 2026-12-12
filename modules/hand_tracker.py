"""
modules/hand_tracker.py — MediaPipe-based hand landmark extraction.

HandTracker processes BGR frames and returns a HandLandmarks dataclass
(or None if no hand is detected or landmarks are invalid).
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config.settings import (
    SNAP_MIN_DETECTION_CONFIDENCE,
    SNAP_MIN_TRACKING_CONFIDENCE,
    TRACKING_GRACE_FRAMES,
)

logger = logging.getLogger(__name__)

# MediaPipe landmark indices
_THUMB_TIP_IDX = 4
_INDEX_TIP_IDX = 8
_MIDDLE_TIP_IDX = 12


@dataclass
class HandLandmarks:
    """Extracted hand information for one detected hand."""
    # Normalised (0–1) positions of key fingertips
    thumb_tip: tuple[float, float]
    middle_tip: tuple[float, float]
    # All 21 normalised landmark positions [(x, y), ...]
    all_landmarks: list[tuple[float, float]] = field(default_factory=list)
    # Detection confidence reported by MediaPipe
    confidence: float = 0.0
    # V2: index finger tip (landmark 8) — defaults to (0.0, 0.0) for backward compat
    index_tip: tuple[float, float] = field(default=(0.0, 0.0))


class HandTracker:
    """
    Wraps MediaPipe Hands for single-hand landmark extraction.

    Usage:
        tracker = HandTracker()
        landmarks = tracker.process(frame)   # returns HandLandmarks | None
        tracker.close()
    """

    def __init__(
        self,
        min_detection_confidence: float = SNAP_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = SNAP_MIN_TRACKING_CONFIDENCE,
        max_num_hands: int = 1,
        grace_frames: int = TRACKING_GRACE_FRAMES,
    ) -> None:
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._grace_frames = grace_frames
        self._missed_frames: int = 0
        self._last_landmarks: Optional[HandLandmarks] = None
        logger.info(
            "HandTracker initialised (det=%.2f, track=%.2f, grace=%d)",
            min_detection_confidence,
            min_tracking_confidence,
            grace_frames,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> Optional[HandLandmarks]:
        """
        Detect hands in a BGR frame and return landmarks for the first hand,
        or None if no hand is found (after the grace period is exhausted).

        Grace period: if fewer than `grace_frames` consecutive misses have
        occurred, the last good landmarks are returned instead of None.
        """
        if frame is None or frame.size == 0:
            return None

        try:
            # MediaPipe requires RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._hands.process(rgb)
        except Exception:
            logger.exception("HandTracker.process raised an exception")
            return None

        if not results.multi_hand_landmarks:
            return self._handle_miss()

        # Use first detected hand
        hand_landmarks = results.multi_hand_landmarks[0]
        lm = hand_landmarks.landmark

        # Validate that we have enough landmarks
        if len(lm) < 21:
            logger.warning("Unexpected landmark count: %d", len(lm))
            return self._handle_miss()

        # Extract key tips
        thumb = lm[_THUMB_TIP_IDX]
        index = lm[_INDEX_TIP_IDX]
        middle = lm[_MIDDLE_TIP_IDX]

        # Sanity-check that values are in plausible range
        if (
            not self._valid_landmark(thumb)
            or not self._valid_landmark(index)
            or not self._valid_landmark(middle)
        ):
            logger.debug("Invalid landmark coordinates detected; skipping frame")
            return self._handle_miss()

        all_lm = [(l.x, l.y) for l in lm]

        # Confidence — available in multi_handedness when present
        confidence = 1.0
        if results.multi_handedness:
            try:
                confidence = results.multi_handedness[0].classification[0].score
            except (IndexError, AttributeError):
                pass

        good = HandLandmarks(
            thumb_tip=(thumb.x, thumb.y),
            middle_tip=(middle.x, middle.y),
            all_landmarks=all_lm,
            confidence=confidence,
            index_tip=(index.x, index.y),
        )
        # Good detection: reset grace counter and cache
        self._missed_frames = 0
        self._last_landmarks = good
        return good

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()
        logger.info("HandTracker closed")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _handle_miss(self) -> Optional[HandLandmarks]:
        """
        Called when a frame produces no valid detection.
        Returns cached landmarks during the grace period; None afterwards.
        """
        self._missed_frames += 1
        if self._missed_frames < self._grace_frames and self._last_landmarks is not None:
            logger.debug(
                "Grace period: miss %d/%d, returning last good landmarks",
                self._missed_frames,
                self._grace_frames,
            )
            return self._last_landmarks
        # Grace exhausted or no prior good frame
        self._last_landmarks = None
        return None

    @staticmethod
    def _valid_landmark(lm) -> bool:
        return (
            0.0 <= lm.x <= 1.0
            and 0.0 <= lm.y <= 1.0
        )
