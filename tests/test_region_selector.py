"""
tests/test_region_selector.py

Tests for RegionSelector.
Mouse events are simulated by calling handle_mouse directly.
"""

import numpy as np
import pytest
import cv2

from modules.region_selector import RegionSelector, Region


@pytest.fixture()
def selector() -> RegionSelector:
    return RegionSelector(frame_width=640, frame_height=480, min_area=400)


def _drag(selector: RegionSelector, x1: int, y1: int, x2: int, y2: int) -> None:
    """Simulate a complete mouse drag from (x1,y1) to (x2,y2)."""
    selector.handle_mouse(cv2.EVENT_LBUTTONDOWN, x1, y1, 0, None)
    selector.handle_mouse(cv2.EVENT_MOUSEMOVE, x2, y2, 0, None)
    selector.handle_mouse(cv2.EVENT_LBUTTONUP, x2, y2, 0, None)


class TestDragDirections:
    def test_top_left_to_bottom_right(self, selector):
        _drag(selector, 100, 100, 200, 200)
        r = selector.get_region()
        assert r is not None
        assert r.x1 == 100 and r.y1 == 100
        assert r.x2 == 200 and r.y2 == 200

    def test_bottom_right_to_top_left(self, selector):
        """Reversed drag direction must produce the same region."""
        _drag(selector, 200, 200, 100, 100)
        r = selector.get_region()
        assert r is not None
        assert r.x1 == 100 and r.y1 == 100
        assert r.x2 == 200 and r.y2 == 200

    def test_top_right_to_bottom_left(self, selector):
        _drag(selector, 300, 50, 100, 150)
        r = selector.get_region()
        assert r is not None
        assert r.x1 == 100 and r.x2 == 300
        assert r.y1 == 50 and r.y2 == 150

    def test_bottom_left_to_top_right(self, selector):
        _drag(selector, 100, 300, 400, 100)
        r = selector.get_region()
        assert r is not None
        assert r.x1 == 100 and r.x2 == 400
        assert r.y1 == 100 and r.y2 == 300


class TestCoordinateOrdering:
    def test_x1_always_less_than_x2(self, selector):
        for (x1, y1, x2, y2) in [(300, 100, 100, 300), (50, 400, 500, 50)]:
            _drag(selector, x1, y1, x2, y2)
            r = selector.get_region()
            if r:
                assert r.x1 <= r.x2, f"x1={r.x1} > x2={r.x2}"

    def test_y1_always_less_than_y2(self, selector):
        for (x1, y1, x2, y2) in [(100, 300, 300, 100), (50, 400, 500, 50)]:
            _drag(selector, x1, y1, x2, y2)
            r = selector.get_region()
            if r:
                assert r.y1 <= r.y2, f"y1={r.y1} > y2={r.y2}"


class TestClamping:
    def test_coordinates_clamped_to_frame(self, selector):
        """Out-of-bounds coordinates must be clamped, not raise."""
        _drag(selector, -50, -50, 700, 600)
        r = selector.get_region()
        assert r is not None
        assert r.x1 >= 0
        assert r.y1 >= 0
        assert r.x2 <= 639
        assert r.y2 <= 479

    def test_exact_boundary(self, selector):
        _drag(selector, 0, 0, 639, 479)
        r = selector.get_region()
        assert r is not None
        assert r.x1 == 0 and r.y1 == 0
        assert r.x2 == 639 and r.y2 == 479


class TestRejection:
    def test_zero_area_rejected(self, selector):
        """A single-point drag (zero area) must be rejected."""
        _drag(selector, 100, 100, 100, 100)
        assert selector.get_region() is None

    def test_below_min_area_rejected(self, selector):
        """5×5 = 25 px² is below the 400 px² minimum."""
        _drag(selector, 100, 100, 105, 105)
        assert selector.get_region() is None

    def test_exactly_min_area_accepted(self, selector):
        """20×20 = 400 px² should be accepted (≥ min_area)."""
        _drag(selector, 100, 100, 120, 120)
        r = selector.get_region()
        assert r is not None
        assert r.area >= 400


class TestClearAndReplace:
    def test_clear_removes_region(self, selector):
        _drag(selector, 50, 50, 300, 300)
        assert selector.get_region() is not None
        selector.clear()
        assert selector.get_region() is None

    def test_second_drag_replaces_first(self, selector):
        _drag(selector, 50, 50, 200, 200)
        _drag(selector, 300, 300, 450, 450)
        r = selector.get_region()
        assert r is not None
        assert r.x1 == 300 and r.y1 == 300


class TestExtract:
    def test_extract_correct_dimensions(self, selector):
        _drag(selector, 100, 100, 200, 200)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        crop = selector.extract(frame)
        assert crop is not None
        assert crop.shape[0] == 100   # y2 - y1
        assert crop.shape[1] == 100   # x2 - x1

    def test_extract_none_without_selection(self, selector):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert selector.extract(frame) is None

    def test_extract_is_a_copy(self, selector):
        """Modifying the crop must not change the original frame."""
        _drag(selector, 50, 50, 150, 150)
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 128
        crop = selector.extract(frame)
        crop[:] = 0
        assert frame[50, 50, 0] == 128


class TestInProgress:
    def test_in_progress_during_drag(self, selector):
        selector.handle_mouse(cv2.EVENT_LBUTTONDOWN, 50, 50, 0, None)
        selector.handle_mouse(cv2.EVENT_MOUSEMOVE, 150, 150, 0, None)
        r = selector.get_in_progress()
        assert r is not None
        assert selector.is_selecting()

    def test_no_in_progress_after_mouseup(self, selector):
        _drag(selector, 50, 50, 150, 150)
        assert selector.get_in_progress() is None
        assert not selector.is_selecting()
