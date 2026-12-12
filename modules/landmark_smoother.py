"""
modules/landmark_smoother.py — Exponential moving average smoothing for HandLandmarks.

LandmarkSmoother applies an EMA filter independently to every landmark coordinate,
reducing jitter without introducing lag proportional to alpha.

  alpha = 1.0  → no smoothing (each call returns the raw input)
  alpha = 0.0  → no update    (state never changes after initialisation)
  alpha = 0.4  → moderate smoothing (recommended default)

The smoother never mutates the input HandLandmarks object.
"""

import logging
from typing import Optional

from config.settings import LANDMARK_SMOOTH_ALPHA
from modules.hand_tracker import HandLandmarks

logger = logging.getLogger(__name__)


class LandmarkSmoother:
    """
    Applies exponential moving average to HandLandmarks.

    For each coordinate component c:
        smoothed_c = alpha * new_c + (1 - alpha) * prev_smoothed_c

    On the first valid input the state is initialised and the original
    landmarks are returned unchanged (no smoothing on first frame).
    None input returns None without updating state.
    """

    def __init__(self, alpha: float = LANDMARK_SMOOTH_ALPHA) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        self._alpha = alpha
        self._state: Optional[HandLandmarks] = None   # last smoothed result
        logger.debug("LandmarkSmoother initialised (alpha=%.3f)", alpha)

    # ── Public API ────────────────────────────────────────────────────────────

    def smooth(self, landmarks: Optional[HandLandmarks]) -> Optional[HandLandmarks]:
        """
        Smooth landmarks with EMA.

        Parameters
        ----------
        landmarks : HandLandmarks | None
            Current raw landmarks, or None if the hand is not detected.

        Returns
        -------
        HandLandmarks | None
            Smoothed landmarks, or None if input is None.
            The returned object is always a new instance; the input is not mutated.
        """
        if landmarks is None:
            return None

        if self._state is None:
            # First valid frame — initialise state and return as-is (copy)
            self._state = self._copy(landmarks)
            return self._state

        # Apply EMA to each component
        smoothed = self._apply_ema(landmarks, self._state)
        self._state = smoothed
        return smoothed

    def reset(self) -> None:
        """Clear internal state (e.g. after a tracking gap)."""
        self._state = None
        logger.debug("LandmarkSmoother state reset")

    # ── Internals ─────────────────────────────────────────────────────────────

    def _apply_ema(self, new: HandLandmarks, prev: HandLandmarks) -> HandLandmarks:
        a = self._alpha
        b = 1.0 - a

        def _blend_point(n: tuple[float, float], p: tuple[float, float]) -> tuple[float, float]:
            return (a * n[0] + b * p[0], a * n[1] + b * p[1])

        # Smooth all_landmarks (zip stops at the shorter list)
        smoothed_all = [
            _blend_point(nl, pl)
            for nl, pl in zip(new.all_landmarks, prev.all_landmarks)
        ]
        # If lengths differ (shouldn't happen, but be safe) append the remainder
        if len(new.all_landmarks) > len(prev.all_landmarks):
            smoothed_all.extend(new.all_landmarks[len(prev.all_landmarks):])

        return HandLandmarks(
            thumb_tip=_blend_point(new.thumb_tip, prev.thumb_tip),
            middle_tip=_blend_point(new.middle_tip, prev.middle_tip),
            index_tip=_blend_point(new.index_tip, prev.index_tip),
            all_landmarks=smoothed_all,
            confidence=new.confidence,          # confidence is not smoothed
        )

    @staticmethod
    def _copy(landmarks: HandLandmarks) -> HandLandmarks:
        """Return a shallow copy of HandLandmarks (new list for all_landmarks)."""
        return HandLandmarks(
            thumb_tip=landmarks.thumb_tip,
            middle_tip=landmarks.middle_tip,
            index_tip=landmarks.index_tip,
            all_landmarks=list(landmarks.all_landmarks),
            confidence=landmarks.confidence,
        )
