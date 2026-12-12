"""
modules/camera.py — Webcam management for SnapToon.

CameraManager handles opening, reading and releasing a single webcam device.
It never raises on read failure; it returns None so the caller can decide.
"""

import logging
from typing import Optional

import cv2
import numpy as np

from config.settings import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    CAMERA_RETRY_ATTEMPTS,
)

logger = logging.getLogger(__name__)


class CameraManager:
    """Encapsulates a single cv2.VideoCapture device."""

    def __init__(
        self,
        index: int = CAMERA_INDEX,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
    ) -> None:
        self._index = index
        self._width = width
        self._height = height
        self._cap: Optional[cv2.VideoCapture] = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self) -> bool:
        """Open the camera.  Returns True on success, False otherwise."""
        logger.info("Opening camera index %d (%dx%d)", self._index, self._width, self._height)
        self._cap = cv2.VideoCapture(self._index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            # CAP_DSHOW can fail on some configs; fall back to default backend
            logger.warning("CAP_DSHOW failed, trying default backend")
            self._cap = cv2.VideoCapture(self._index)

        if not self._cap.isOpened():
            logger.error("Cannot open camera index %d", self._index)
            self._cap = None
            return False

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        logger.info("Camera opened successfully")
        return True

    def release(self) -> None:
        """Release camera resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera released")

    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    # ── Frame capture ─────────────────────────────────────────────────────────

    def read(self) -> Optional[np.ndarray]:
        """
        Capture one frame.  Returns a BGR ndarray on success, or None on failure.
        Does NOT raise; callers should check for None.
        """
        if self._cap is None:
            return None

        for attempt in range(CAMERA_RETRY_ATTEMPTS):
            ret, frame = self._cap.read()
            if ret and frame is not None and frame.size > 0:
                return frame
            logger.warning("Frame read failed (attempt %d/%d)", attempt + 1, CAMERA_RETRY_ATTEMPTS)

        logger.error("All %d read attempts failed; camera may be disconnected", CAMERA_RETRY_ATTEMPTS)
        return None

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height
