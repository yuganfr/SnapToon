"""
modules/optical_flow_tracker.py — Lucas-Kanade sparse optical flow region tracker.

OpticalFlowTracker follows a selected Region across frames by tracking a sparse
set of good features.  When tracking confidence drops too low, it declares
failure and the caller should re-initialise or fall back.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config.settings import (
    OF_MAX_CORNERS,
    OF_QUALITY_LEVEL,
    OF_MIN_DISTANCE,
    OF_BLOCK_SIZE,
    OF_WIN_SIZE,
    OF_MAX_LEVEL,
    OF_MIN_CONFIDENCE,
    OF_MIN_FEATURES,
    MIN_REGION_AREA,
    FRAME_WIDTH,
    FRAME_HEIGHT,
)
from modules.region_selector import Region

logger = logging.getLogger(__name__)


@dataclass
class OFConfig:
    """Configuration for OpticalFlowTracker."""
    max_corners: int = OF_MAX_CORNERS
    quality_level: float = OF_QUALITY_LEVEL
    min_distance: float = OF_MIN_DISTANCE
    block_size: int = OF_BLOCK_SIZE
    win_size: tuple = OF_WIN_SIZE
    max_level: int = OF_MAX_LEVEL
    min_confidence: float = OF_MIN_CONFIDENCE
    min_features: int = OF_MIN_FEATURES


@dataclass
class TrackingResult:
    """Result of one optical flow update step."""
    region: Region           # updated bounding box in pixel coords
    confidence: float        # 0.0–1.0: ratio of tracked to initial features
    is_valid: bool           # False = tracking failure
    tracked_points: int      # number of features tracked this frame
    lost_points: int         # number of features lost this frame


class OpticalFlowTracker:
    """
    Tracks a Region across frames using Lucas-Kanade sparse optical flow.

    Usage::

        tracker = OpticalFlowTracker()
        ok = tracker.initialize(first_frame, region)
        if ok:
            result = tracker.update(next_frame)
            if result and result.is_valid:
                current_region = result.region
    """

    def __init__(self, config: Optional[OFConfig] = None) -> None:
        self._cfg = config or OFConfig()

        # State
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_points: Optional[np.ndarray] = None   # shape (N,1,2) float32
        self._initial_count: int = 0
        self._region: Optional[Region] = None

        # Frame dimensions for clamping
        self._fw: int = FRAME_WIDTH
        self._fh: int = FRAME_HEIGHT

    # ── Public API ────────────────────────────────────────────────────────────

    def initialize(self, frame: np.ndarray, region: Region) -> bool:
        """
        Extract good features inside *region* from *frame*.

        Returns True if enough features were found, False otherwise.
        On False the tracker is NOT initialised; call again with a better frame.
        """
        if frame is None or frame.size == 0:
            logger.warning("OpticalFlowTracker.initialize: empty frame")
            return False

        gray = self._to_gray(frame)
        self._fw = frame.shape[1]
        self._fh = frame.shape[0]

        # Build a mask that is white only inside the region
        mask = np.zeros(gray.shape, dtype=np.uint8)
        mask[region.y1:region.y2, region.x1:region.x2] = 255

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self._cfg.max_corners,
            qualityLevel=self._cfg.quality_level,
            minDistance=self._cfg.min_distance,
            blockSize=self._cfg.block_size,
            mask=mask,
        )

        if points is None or len(points) < self._cfg.min_features:
            logger.info(
                "OpticalFlowTracker.initialize: insufficient features (%s found)",
                len(points) if points is not None else 0,
            )
            self.reset()
            return False

        self._prev_gray = gray
        self._prev_points = points.astype(np.float32)
        self._initial_count = len(points)
        self._region = region
        logger.info(
            "OpticalFlowTracker initialised: %d features in %s",
            self._initial_count, region,
        )
        return True

    def update(self, frame: np.ndarray) -> Optional[TrackingResult]:
        """
        Advance tracking by one frame.

        Returns None if not initialised.
        Returns a TrackingResult with is_valid=False on tracking failure.
        """
        if not self.is_initialized():
            return None

        if frame is None or frame.size == 0:
            logger.warning("OpticalFlowTracker.update: empty frame")
            return self._failure_result()

        gray = self._to_gray(frame)
        self._fw = frame.shape[1]
        self._fh = frame.shape[0]

        # Lucas-Kanade forward pass
        lk_params = dict(
            winSize=self._cfg.win_size,
            maxLevel=self._cfg.max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

        new_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            self._prev_points,
            None,
            **lk_params,
        )

        # Filter good points
        if status is None:
            return self._failure_result()

        good_mask = status.ravel() == 1
        # new_points has shape (N, 1, 2) from calcOpticalFlowPyrLK — reshape to (N, 2)
        good_new = new_points[good_mask].reshape(-1, 2)
        good_old = self._prev_points[good_mask].reshape(-1, 2)

        tracked = int(good_mask.sum())
        lost = int((~good_mask).sum())
        confidence = tracked / self._initial_count if self._initial_count > 0 else 0.0

        # Failure check
        if confidence < self._cfg.min_confidence or tracked == 0:
            logger.info(
                "Tracking failure: conf=%.2f tracked=%d lost=%d",
                confidence, tracked, lost,
            )
            return TrackingResult(
                region=self._region,
                confidence=confidence,
                is_valid=False,
                tracked_points=tracked,
                lost_points=lost,
            )

        # Compute median displacement and shift the region
        if tracked > 0:
            displacements = good_new - good_old       # (N, 2)
            dx = float(np.median(displacements[:, 0]))
            dy = float(np.median(displacements[:, 1]))
        else:
            dx, dy = 0.0, 0.0

        new_region = self._shift_region(self._region, dx, dy)

        # Reject if region shrank below minimum area
        if new_region.area < MIN_REGION_AREA:
            logger.info("Tracking rejected: region shrank below MIN_REGION_AREA")
            return TrackingResult(
                region=self._region,
                confidence=confidence,
                is_valid=False,
                tracked_points=tracked,
                lost_points=lost,
            )

        # Update state
        self._prev_gray = gray
        self._prev_points = good_new.reshape(-1, 1, 2)
        self._region = new_region

        # Re-initialise features if tracked count has dropped too low
        if tracked < self._cfg.min_features:
            logger.debug("Tracked count %d < min_features; re-extracting", tracked)
            self._reinitialize_features(gray)

        return TrackingResult(
            region=self._region,
            confidence=confidence,
            is_valid=True,
            tracked_points=tracked,
            lost_points=lost,
        )

    def reset(self) -> None:
        """Clear all tracking state."""
        self._prev_gray = None
        self._prev_points = None
        self._initial_count = 0
        self._region = None
        logger.debug("OpticalFlowTracker reset")

    def is_initialized(self) -> bool:
        """True if the tracker holds valid state from a previous initialize()."""
        return (
            self._prev_gray is not None
            and self._prev_points is not None
            and self._region is not None
        )

    @property
    def current_region(self) -> Optional[Region]:
        """The most recently computed region, or None if not initialised."""
        return self._region

    # ── Internals ─────────────────────────────────────────────────────────────

    @staticmethod
    def _to_gray(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return frame
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def _shift_region(self, region: Region, dx: float, dy: float) -> Region:
        """Translate *region* by (dx, dy) and clamp to frame bounds."""
        x1 = int(round(region.x1 + dx))
        y1 = int(round(region.y1 + dy))
        x2 = int(round(region.x2 + dx))
        y2 = int(round(region.y2 + dy))

        # Clamp
        x1 = max(0, min(x1, self._fw - 1))
        y1 = max(0, min(y1, self._fh - 1))
        x2 = max(0, min(x2, self._fw - 1))
        y2 = max(0, min(y2, self._fh - 1))

        # Keep ordering
        if x1 > x2:
            x1, x2 = x2, x1
        if y1 > y2:
            y1, y2 = y2, y1

        return Region(x1, y1, x2, y2)

    def _failure_result(self) -> TrackingResult:
        return TrackingResult(
            region=self._region if self._region else Region(0, 0, 1, 1),
            confidence=0.0,
            is_valid=False,
            tracked_points=0,
            lost_points=self._initial_count,
        )

    def _reinitialize_features(self, gray: np.ndarray) -> None:
        """Re-extract features inside the current region from a fresh gray frame."""
        if self._region is None:
            return
        mask = np.zeros(gray.shape, dtype=np.uint8)
        r = self._region
        mask[r.y1:r.y2, r.x1:r.x2] = 255
        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self._cfg.max_corners,
            qualityLevel=self._cfg.quality_level,
            minDistance=self._cfg.min_distance,
            blockSize=self._cfg.block_size,
            mask=mask,
        )
        if points is not None and len(points) >= self._cfg.min_features:
            self._prev_points = points.astype(np.float32)
            self._initial_count = len(points)
            logger.debug("Re-extracted %d features", len(points))
