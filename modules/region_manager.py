"""
modules/region_manager.py — Multi-region management for SnapToon V4.

RegionManager holds a collection of independent ManagedRegion entries, each with
its own status, effect preset and optional optical flow tracker.

Overlap handling: when multiple active regions overlap, effects are applied in
insertion order — later regions paint over earlier ones.  This is deterministic
and intentional.
"""

import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from config.settings import FRAME_WIDTH, FRAME_HEIGHT, MIN_REGION_AREA
from modules.region_selector import Region
from modules.optical_flow_tracker import OpticalFlowTracker

logger = logging.getLogger(__name__)


class RegionStatus(Enum):
    IDLE = "IDLE"           # region exists, effect off
    ACTIVE = "ACTIVE"       # cartoon effect on
    TRACKING = "TRACKING"   # optical flow tracking enabled
    LOST = "LOST"           # tracking failure


@dataclass
class ManagedRegion:
    """One tracked/managed region entry."""
    id: str                                      # uuid4 string
    region: Region                               # current bounding box
    status: RegionStatus
    effect_preset: str                           # preset name key
    tracking_confidence: float                   # 0.0–1.0
    tracker: Optional[OpticalFlowTracker]        # None if tracking disabled


class RegionManager:
    """
    Manages a collection of independent ManagedRegions.

    Thread-safety: not thread-safe; calls must be serialised by the caller.
    """

    def __init__(
        self,
        frame_w: int = FRAME_WIDTH,
        frame_h: int = FRAME_HEIGHT,
        min_area: int = MIN_REGION_AREA,
    ) -> None:
        self._fw = frame_w
        self._fh = frame_h
        self._min_area = min_area
        # Ordered dict preserves insertion order (Python 3.7+)
        self._regions: dict[str, ManagedRegion] = {}

    # ── CRUD ─────────────────────────────────────────────────────────────────

    def add_region(self, region: Region, effect_preset: str = "classic") -> Optional[str]:
        """
        Add a region to the manager.

        Returns the region id string, or None if the area is below min_area.
        """
        if region.area < self._min_area:
            logger.info(
                "RegionManager.add_region rejected: area %d < min_area %d",
                region.area, self._min_area,
            )
            return None

        rid = str(uuid.uuid4())
        mr = ManagedRegion(
            id=rid,
            region=region,
            status=RegionStatus.IDLE,
            effect_preset=effect_preset,
            tracking_confidence=1.0,
            tracker=None,
        )
        self._regions[rid] = mr
        logger.info("RegionManager: added region id=%s preset=%s %s", rid, effect_preset, region)
        return rid

    def remove_region(self, region_id: str) -> bool:
        """Remove a region by id.  Returns False if the id is not found."""
        if region_id not in self._regions:
            logger.debug("RegionManager.remove_region: unknown id %s", region_id)
            return False
        mr = self._regions.pop(region_id)
        if mr.tracker is not None:
            mr.tracker.reset()
        logger.info("RegionManager: removed region id=%s", region_id)
        return True

    def get_region(self, region_id: str) -> Optional[ManagedRegion]:
        """Return a ManagedRegion by id, or None."""
        return self._regions.get(region_id)

    # ── Queries ───────────────────────────────────────────────────────────────

    def all_regions(self) -> list[ManagedRegion]:
        """All regions in insertion order."""
        return list(self._regions.values())

    def active_regions(self) -> list[ManagedRegion]:
        """Regions whose status is ACTIVE, in insertion order."""
        return [r for r in self._regions.values() if r.status == RegionStatus.ACTIVE]

    def count(self) -> int:
        return len(self._regions)

    # ── State mutations ───────────────────────────────────────────────────────

    def toggle_active(self, region_id: str) -> bool:
        """
        Toggle a region between IDLE and ACTIVE.

        Returns the new active state (True = ACTIVE).
        Returns False if the id is not found.
        """
        mr = self._regions.get(region_id)
        if mr is None:
            logger.warning("RegionManager.toggle_active: unknown id %s", region_id)
            return False
        if mr.status == RegionStatus.ACTIVE:
            mr.status = RegionStatus.IDLE
            logger.debug("Region %s: ACTIVE → IDLE", region_id)
            return False
        else:
            mr.status = RegionStatus.ACTIVE
            logger.debug("Region %s: %s → ACTIVE", region_id, mr.status)
            return True

    def toggle_tracking(self, region_id: str, frame: np.ndarray) -> bool:
        """
        Start or stop optical flow tracking for the given region.

        If tracking is already running, stop it (set status back to previous
        non-tracking state).  If not running, initialise a tracker.

        Returns True if tracking is now active, False otherwise.
        """
        mr = self._regions.get(region_id)
        if mr is None:
            logger.warning("RegionManager.toggle_tracking: unknown id %s", region_id)
            return False

        if mr.status == RegionStatus.TRACKING:
            # Stop tracking
            if mr.tracker is not None:
                mr.tracker.reset()
                mr.tracker = None
            mr.status = RegionStatus.IDLE
            logger.info("Region %s: tracking stopped", region_id)
            return False

        # Start tracking
        tracker = OpticalFlowTracker()
        ok = tracker.initialize(frame, mr.region)
        if not ok:
            logger.warning("Region %s: tracker initialisation failed", region_id)
            return False
        mr.tracker = tracker
        mr.status = RegionStatus.TRACKING
        logger.info("Region %s: tracking started", region_id)
        return True

    def update_tracking(self, frame: np.ndarray) -> None:
        """
        Advance optical flow tracking for all TRACKING regions.
        Call once per frame.
        """
        for mr in self._regions.values():
            if mr.status != RegionStatus.TRACKING or mr.tracker is None:
                continue
            result = mr.tracker.update(frame)
            if result is None:
                continue
            mr.tracking_confidence = result.confidence
            if result.is_valid:
                mr.region = result.region
            else:
                mr.status = RegionStatus.LOST
                mr.tracking_confidence = 0.0
                logger.info("Region %s: tracking lost", mr.id)

    def activate_all(self) -> None:
        """Set all regions to ACTIVE."""
        for mr in self._regions.values():
            mr.status = RegionStatus.ACTIVE

    def deactivate_all(self) -> None:
        """Set all non-TRACKING regions to IDLE."""
        for mr in self._regions.values():
            if mr.status != RegionStatus.TRACKING:
                mr.status = RegionStatus.IDLE

    def clear_all(self) -> None:
        """Remove all regions and reset their trackers."""
        for mr in self._regions.values():
            if mr.tracker is not None:
                mr.tracker.reset()
        self._regions.clear()
        logger.info("RegionManager: all regions cleared")
