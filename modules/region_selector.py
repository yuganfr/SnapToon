"""
modules/region_selector.py — Mouse-driven rectangular region selection.

RegionSelector processes OpenCV mouse events and maintains the current selection.
Coordinates are always normalised to (x1 ≤ x2, y1 ≤ y2) and clamped to the frame.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config.settings import FRAME_WIDTH, FRAME_HEIGHT, MIN_REGION_AREA

logger = logging.getLogger(__name__)


@dataclass
class Region:
    """An axis-aligned bounding rectangle within a frame."""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    def __repr__(self) -> str:
        return f"Region(x1={self.x1}, y1={self.y1}, x2={self.x2}, y2={self.y2}, area={self.area})"


class RegionSelector:
    """
    Handles mouse-drag region selection.

    Usage:
        selector = RegionSelector(640, 480)
        cv2.setMouseCallback(window_name, selector.handle_mouse)
    """

    def __init__(
        self,
        frame_width: int = FRAME_WIDTH,
        frame_height: int = FRAME_HEIGHT,
        min_area: int = MIN_REGION_AREA,
    ) -> None:
        self._fw = frame_width
        self._fh = frame_height
        self._min_area = min_area

        self._start: Optional[tuple[int, int]] = None      # mouse-down point
        self._current: Optional[tuple[int, int]] = None    # current drag point
        self._region: Optional[Region] = None              # finalised region
        self._selecting: bool = False

    # ── OpenCV mouse callback ─────────────────────────────────────────────────

    def handle_mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        """Drop this directly into cv2.setMouseCallback."""
        x = self._clamp_x(x)
        y = self._clamp_y(y)

        if event == cv2.EVENT_LBUTTONDOWN:
            self._start = (x, y)
            self._current = (x, y)
            self._selecting = True
            logger.debug("Selection started at (%d, %d)", x, y)

        elif event == cv2.EVENT_MOUSEMOVE and self._selecting:
            self._current = (x, y)

        elif event == cv2.EVENT_LBUTTONUP and self._selecting:
            self._selecting = False
            self._current = (x, y)
            self._finalise()

    # ── Public API ────────────────────────────────────────────────────────────

    def get_region(self) -> Optional[Region]:
        """Return the last validated region, or None."""
        return self._region

    def get_in_progress(self) -> Optional[Region]:
        """
        Return a Region representing the ongoing drag (before mouse-up).
        Returns None if no drag is in progress.
        """
        if not self._selecting or self._start is None or self._current is None:
            return None
        return self._make_region(self._start, self._current)

    def clear(self) -> None:
        self._region = None
        self._start = None
        self._current = None
        self._selecting = False
        logger.debug("Selection cleared")

    def is_selecting(self) -> bool:
        return self._selecting

    def extract(self, frame: np.ndarray) -> Optional[np.ndarray]:
        """
        Return a copy of the region crop from *frame*, or None if no selection.
        """
        if self._region is None:
            return None
        r = self._region
        return frame[r.y1:r.y2, r.x1:r.x2].copy()

    # ── Internals ─────────────────────────────────────────────────────────────

    def _finalise(self) -> None:
        if self._start is None or self._current is None:
            return
        region = self._make_region(self._start, self._current)
        if region.area < self._min_area:
            logger.info("Selection rejected: area %d < minimum %d", region.area, self._min_area)
            self._region = None
        else:
            self._region = region
            logger.info("Region selected: %s", self._region)

    def _make_region(self, p1: tuple[int, int], p2: tuple[int, int]) -> Region:
        x1 = self._clamp_x(min(p1[0], p2[0]))
        y1 = self._clamp_y(min(p1[1], p2[1]))
        x2 = self._clamp_x(max(p1[0], p2[0]))
        y2 = self._clamp_y(max(p1[1], p2[1]))
        return Region(x1, y1, x2, y2)

    def _clamp_x(self, x: int) -> int:
        return max(0, min(x, self._fw - 1))

    def _clamp_y(self, y: int) -> int:
        return max(0, min(y, self._fh - 1))
