"""
tests/test_region_manager.py

Tests for RegionManager.
"""

import numpy as np
import pytest

from modules.region_manager import RegionManager, RegionStatus, ManagedRegion
from modules.region_selector import Region


# ── Helpers ───────────────────────────────────────────────────────────────────

def _region(x1=50, y1=50, x2=200, y2=180) -> Region:
    return Region(x1, y1, x2, y2)


def _small_region() -> Region:
    """Area below default MIN_REGION_AREA (400)."""
    return Region(0, 0, 10, 10)   # area = 100


def _textured_frame(h: int = 240, w: int = 320) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.fixture()
def manager() -> RegionManager:
    return RegionManager(frame_w=320, frame_h=240, min_area=400)


# ── add_region ────────────────────────────────────────────────────────────────

class TestAddRegion:
    def test_returns_string_id(self, manager):
        rid = manager.add_region(_region())
        assert isinstance(rid, str)
        assert len(rid) > 0

    def test_returns_unique_ids(self, manager):
        ids = [manager.add_region(_region()) for _ in range(5)]
        assert len(set(ids)) == 5

    def test_rejects_below_min_area(self, manager):
        rid = manager.add_region(_small_region())
        assert rid is None

    def test_region_stored_correctly(self, manager):
        r = _region()
        rid = manager.add_region(r)
        mr = manager.get_region(rid)
        assert mr is not None
        assert mr.region == r

    def test_default_preset_is_classic(self, manager):
        rid = manager.add_region(_region())
        mr = manager.get_region(rid)
        assert mr.effect_preset == "classic"

    def test_custom_preset_stored(self, manager):
        rid = manager.add_region(_region(), effect_preset="strong_edge")
        mr = manager.get_region(rid)
        assert mr.effect_preset == "strong_edge"

    def test_new_region_starts_idle(self, manager):
        rid = manager.add_region(_region())
        mr = manager.get_region(rid)
        assert mr.status == RegionStatus.IDLE


# ── remove_region ─────────────────────────────────────────────────────────────

class TestRemoveRegion:
    def test_removes_correct_region(self, manager):
        rid = manager.add_region(_region())
        ok = manager.remove_region(rid)
        assert ok is True
        assert manager.get_region(rid) is None

    def test_unknown_id_returns_false(self, manager):
        ok = manager.remove_region("not-a-real-id")
        assert ok is False

    def test_count_decreases(self, manager):
        rid = manager.add_region(_region())
        assert manager.count() == 1
        manager.remove_region(rid)
        assert manager.count() == 0

    def test_other_regions_unaffected(self, manager):
        rid1 = manager.add_region(_region(50, 50, 200, 180))
        rid2 = manager.add_region(_region(10, 10, 100, 100))
        manager.remove_region(rid1)
        assert manager.get_region(rid2) is not None


# ── toggle_active ─────────────────────────────────────────────────────────────

class TestToggleActive:
    def test_idle_to_active(self, manager):
        rid = manager.add_region(_region())
        new_state = manager.toggle_active(rid)
        assert new_state is True
        assert manager.get_region(rid).status == RegionStatus.ACTIVE

    def test_active_to_idle(self, manager):
        rid = manager.add_region(_region())
        manager.toggle_active(rid)                 # → ACTIVE
        new_state = manager.toggle_active(rid)      # → IDLE
        assert new_state is False
        assert manager.get_region(rid).status == RegionStatus.IDLE

    def test_unknown_id_returns_false(self, manager):
        result = manager.toggle_active("ghost-id")
        assert result is False


# ── all_regions / active_regions ──────────────────────────────────────────────

class TestQueries:
    def test_all_regions_returns_all(self, manager):
        manager.add_region(_region(50, 50, 200, 180))
        manager.add_region(_region(10, 10, 100, 100))
        assert len(manager.all_regions()) == 2

    def test_active_regions_returns_only_active(self, manager):
        rid1 = manager.add_region(_region(50, 50, 200, 180))
        rid2 = manager.add_region(_region(10, 10, 100, 100))
        manager.toggle_active(rid1)   # make first active
        active = manager.active_regions()
        assert len(active) == 1
        assert active[0].id == rid1

    def test_active_regions_empty_initially(self, manager):
        manager.add_region(_region())
        assert manager.active_regions() == []

    def test_count_accurate(self, manager):
        assert manager.count() == 0
        manager.add_region(_region(50, 50, 200, 180))
        assert manager.count() == 1
        manager.add_region(_region(10, 10, 100, 100))
        assert manager.count() == 2


# ── clear_all ─────────────────────────────────────────────────────────────────

class TestClearAll:
    def test_empties_manager(self, manager):
        manager.add_region(_region(50, 50, 200, 180))
        manager.add_region(_region(10, 10, 100, 100))
        manager.clear_all()
        assert manager.count() == 0
        assert manager.all_regions() == []

    def test_clear_all_idempotent(self, manager):
        manager.clear_all()
        manager.clear_all()
        assert manager.count() == 0


# ── Overlapping regions ───────────────────────────────────────────────────────

class TestOverlappingRegions:
    def test_overlapping_regions_coexist(self, manager):
        """Two overlapping regions must both be accepted."""
        rid1 = manager.add_region(_region(50, 50, 200, 180))
        rid2 = manager.add_region(_region(100, 100, 250, 220))
        assert rid1 is not None
        assert rid2 is not None
        assert manager.count() == 2

    def test_overlapping_regions_independent(self, manager):
        rid1 = manager.add_region(_region(50, 50, 200, 180))
        rid2 = manager.add_region(_region(100, 100, 250, 220))
        manager.toggle_active(rid1)
        active = manager.active_regions()
        assert len(active) == 1
        assert active[0].id == rid1


# ── update_tracking ───────────────────────────────────────────────────────────

class TestUpdateTracking:
    def test_does_not_crash_without_trackers(self, manager):
        manager.add_region(_region())
        frame = _textured_frame()
        # No TRACKING regions — should be a no-op
        manager.update_tracking(frame)   # must not raise

    def test_does_not_crash_on_empty_manager(self, manager):
        frame = _textured_frame()
        manager.update_tracking(frame)   # must not raise


# ── activate_all / deactivate_all ────────────────────────────────────────────

class TestBulkActivation:
    def test_activate_all(self, manager):
        for _ in range(3):
            manager.add_region(_region())
        manager.activate_all()
        assert all(r.status == RegionStatus.ACTIVE for r in manager.all_regions())

    def test_deactivate_all(self, manager):
        for _ in range(3):
            rid = manager.add_region(_region())
            manager.toggle_active(rid)
        manager.deactivate_all()
        assert all(r.status == RegionStatus.IDLE for r in manager.all_regions())
