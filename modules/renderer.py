"""
modules/renderer.py — Composites the processed frame and draws the UI overlay.

Renderer is stateless; it takes inputs and returns a display-ready BGR frame.
"""

import logging
from typing import Optional

import cv2
import numpy as np

from config.settings import (
    RECT_COLOR_IDLE,
    RECT_COLOR_ACTIVE,
    RECT_COLOR_SELECTING,
    FONT_SCALE,
    FONT_THICKNESS,
    STATUS_BAR_HEIGHT,
    TEXT_COLOR,
    TEXT_BG_COLOR,
    LANDMARK_COLOR,
    LANDMARK_RADIUS,
    FRAME_WIDTH,
    FRAME_HEIGHT,
)
from modules.region_selector import Region
from modules.state_manager import AppState
from modules.hand_tracker import HandLandmarks

logger = logging.getLogger(__name__)

_FONT = cv2.FONT_HERSHEY_SIMPLEX

_KEYBOARD_LEGEND = (
    "SPACE: toggle | C: clear | R: reset | D: debug | G: gesture | Q/ESC: quit"
)

# Cyan colour for gesture preview rectangle (BGR)
_GESTURE_PREVIEW_COLOR: tuple = (255, 220, 0)


class Renderer:
    """Assembles the final display frame."""

    def __init__(
        self,
        frame_width: int = FRAME_WIDTH,
        frame_height: int = FRAME_HEIGHT,
    ) -> None:
        self._fw = frame_width
        self._fh = frame_height

    def render(
        self,
        frame: np.ndarray,
        region: Optional[Region],
        in_progress_region: Optional[Region],
        state: AppState,
        landmarks: Optional[HandLandmarks],
        fps: float,
        debug: bool = False,
        # V2 additions — keyword-only with defaults for backward compatibility
        gesture_preview: Optional[Region] = None,
        pinch_state: str = "",
    ) -> np.ndarray:
        """
        Composite the display frame.

        Parameters
        ----------
        frame : np.ndarray
            The current BGR frame (possibly with cartoon ROI already written in).
        region : Region | None
            Finalised selection region.
        in_progress_region : Region | None
            Region being dragged but not yet finalised (mouse selection).
        state : AppState
            Current application state.
        landmarks : HandLandmarks | None
            Current hand landmarks (used in debug mode).
        fps : float
            Measured frames per second.
        debug : bool
            Whether to draw landmark dots and extra info.
        gesture_preview : Region | None
            In-progress gesture (pinch) selection region.
        pinch_state : str
            Current PinchSelector state name (shown in debug mode).

        Returns
        -------
        np.ndarray
            Display-ready BGR image.
        """
        display = frame.copy()

        # 1. Draw in-progress mouse selection (dragging)
        if in_progress_region is not None:
            self._draw_rect(display, in_progress_region, RECT_COLOR_SELECTING, thickness=1)

        # 2. Draw in-progress gesture selection (pinch preview) — thin cyan rect
        if gesture_preview is not None:
            self._draw_rect(display, gesture_preview, _GESTURE_PREVIEW_COLOR, thickness=1)

        # 3. Draw finalised region
        if region is not None:
            color = RECT_COLOR_ACTIVE if state == AppState.TRANSFORM_ACTIVE else RECT_COLOR_IDLE
            self._draw_rect(display, region, color, thickness=2)

        # 4. Status bar (top)
        self._draw_status_bar(display, state, fps)

        # 5. Keyboard legend (bottom)
        self._draw_legend(display)

        # 6. Debug overlay
        if debug:
            self._draw_debug(display, landmarks, state, pinch_state)

        return display

    # ── Drawing helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _draw_rect(frame: np.ndarray, region: Region, color: tuple, thickness: int = 2) -> None:
        cv2.rectangle(frame, (region.x1, region.y1), (region.x2, region.y2), color, thickness)

    def _draw_status_bar(self, frame: np.ndarray, state: AppState, fps: float) -> None:
        # Semi-transparent background strip at the top
        bar = frame[:STATUS_BAR_HEIGHT]
        cv2.addWeighted(bar, 0.4, np.zeros_like(bar), 0.6, 0, bar)

        status_text = f"STATE: {state.value}  |  FPS: {fps:.1f}"
        cv2.putText(
            frame,
            status_text,
            (6, STATUS_BAR_HEIGHT - 7),
            _FONT,
            FONT_SCALE,
            TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    def _draw_legend(self, frame: np.ndarray) -> None:
        y = self._fh - 8
        # Semi-transparent background strip at the bottom
        bar = frame[self._fh - STATUS_BAR_HEIGHT:]
        cv2.addWeighted(bar, 0.4, np.zeros_like(bar), 0.6, 0, bar)
        cv2.putText(
            frame,
            _KEYBOARD_LEGEND,
            (6, y),
            _FONT,
            FONT_SCALE * 0.85,
            TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    def _draw_debug(
        self,
        frame: np.ndarray,
        landmarks: Optional[HandLandmarks],
        state: AppState,
        pinch_state: str = "",
    ) -> None:
        if landmarks is None:
            cv2.putText(
                frame, "HAND: not detected",
                (6, STATUS_BAR_HEIGHT + 18),
                _FONT, FONT_SCALE, (0, 100, 255), FONT_THICKNESS, cv2.LINE_AA,
            )
            # Still show pinch state even when no hand
            if pinch_state:
                cv2.putText(
                    frame, f"PINCH: {pinch_state}",
                    (6, STATUS_BAR_HEIGHT + 36),
                    _FONT, FONT_SCALE, (200, 200, 0), FONT_THICKNESS, cv2.LINE_AA,
                )
            return

        h, w = frame.shape[:2]
        for lx, ly in landmarks.all_landmarks:
            px = int(lx * w)
            py = int(ly * h)
            cv2.circle(frame, (px, py), LANDMARK_RADIUS, LANDMARK_COLOR, -1)

        # Highlight thumb tip and middle tip
        tx = int(landmarks.thumb_tip[0] * w)
        ty = int(landmarks.thumb_tip[1] * h)
        mx = int(landmarks.middle_tip[0] * w)
        my = int(landmarks.middle_tip[1] * h)
        cv2.circle(frame, (tx, ty), LANDMARK_RADIUS + 2, (0, 255, 255), 2)
        cv2.circle(frame, (mx, my), LANDMARK_RADIUS + 2, (255, 100, 0), 2)
        cv2.line(frame, (tx, ty), (mx, my), (200, 200, 200), 1)

        # Highlight index tip (V2)
        ix = int(landmarks.index_tip[0] * w)
        iy = int(landmarks.index_tip[1] * h)
        cv2.circle(frame, (ix, iy), LANDMARK_RADIUS + 2, _GESTURE_PREVIEW_COLOR, 2)
        cv2.line(frame, (tx, ty), (ix, iy), (180, 255, 180), 1)

        import math
        dist = math.sqrt(
            (landmarks.thumb_tip[0] - landmarks.middle_tip[0]) ** 2
            + (landmarks.thumb_tip[1] - landmarks.middle_tip[1]) ** 2
        )
        cv2.putText(
            frame,
            f"HAND: conf={landmarks.confidence:.2f} snap_dist={dist:.3f}",
            (6, STATUS_BAR_HEIGHT + 18),
            _FONT, FONT_SCALE, (0, 255, 180), FONT_THICKNESS, cv2.LINE_AA,
        )

        if pinch_state:
            pinch_dist = math.sqrt(
                (landmarks.thumb_tip[0] - landmarks.index_tip[0]) ** 2
                + (landmarks.thumb_tip[1] - landmarks.index_tip[1]) ** 2
            )
            cv2.putText(
                frame,
                f"PINCH: {pinch_state}  dist={pinch_dist:.3f}",
                (6, STATUS_BAR_HEIGHT + 36),
                _FONT, FONT_SCALE, (200, 200, 0), FONT_THICKNESS, cv2.LINE_AA,
            )
