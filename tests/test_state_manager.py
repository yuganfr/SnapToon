"""
tests/test_state_manager.py

Tests for StateManager state transitions.
"""

import pytest

from modules.state_manager import StateManager, AppState


@pytest.fixture()
def sm() -> StateManager:
    return StateManager()


class TestInitialState:
    def test_starts_idle(self, sm):
        assert sm.state == AppState.IDLE


class TestRegionTransitions:
    def test_idle_to_region_selected(self, sm):
        sm.on_region_selected()
        assert sm.state == AppState.REGION_SELECTED

    def test_region_selected_to_idle_on_clear(self, sm):
        sm.on_region_selected()
        sm.on_region_cleared()
        assert sm.state == AppState.IDLE

    def test_clear_from_idle_stays_idle(self, sm):
        sm.on_region_cleared()
        assert sm.state == AppState.IDLE


class TestSnapTransitions:
    def test_region_selected_to_transform_active(self, sm):
        sm.on_region_selected()
        sm.on_snap()
        assert sm.state == AppState.TRANSFORM_ACTIVE

    def test_transform_active_to_region_selected(self, sm):
        sm.on_region_selected()
        sm.on_snap()
        sm.on_snap()
        assert sm.state == AppState.REGION_SELECTED

    def test_snap_from_idle_ignored(self, sm):
        sm.on_snap()
        assert sm.state == AppState.IDLE

    def test_snap_toggles_multiple_times(self, sm):
        sm.on_region_selected()
        for _ in range(3):
            sm.on_snap()
        # 3 snaps: REGION_SELECTED → ACTIVE → REGION_SELECTED → ACTIVE
        assert sm.state == AppState.TRANSFORM_ACTIVE


class TestHandLostAndFound:
    def test_region_selected_to_hand_not_detected(self, sm):
        sm.on_region_selected()
        sm.on_hand_lost()
        assert sm.state == AppState.HAND_NOT_DETECTED

    def test_hand_found_restores_region_selected(self, sm):
        sm.on_region_selected()
        sm.on_hand_lost()
        sm.on_hand_found()
        assert sm.state == AppState.REGION_SELECTED

    def test_hand_found_restores_transform_active(self, sm):
        sm.on_region_selected()
        sm.on_snap()
        sm.on_hand_lost()
        sm.on_hand_found()
        assert sm.state == AppState.TRANSFORM_ACTIVE

    def test_repeated_hand_lost_safe(self, sm):
        sm.on_hand_lost()
        sm.on_hand_lost()
        assert sm.state == AppState.HAND_NOT_DETECTED

    def test_hand_found_from_idle_restores_idle(self, sm):
        sm.on_hand_lost()
        sm.on_hand_found()
        assert sm.state == AppState.IDLE


class TestCameraError:
    def test_camera_error_from_any_state(self, sm):
        for setup in [lambda: None, sm.on_region_selected]:
            sm.on_reset()
            setup()
            sm.on_camera_error()
            assert sm.state == AppState.CAMERA_ERROR


class TestReset:
    def test_reset_from_transform_active(self, sm):
        sm.on_region_selected()
        sm.on_snap()
        sm.on_reset()
        assert sm.state == AppState.IDLE

    def test_reset_from_camera_error(self, sm):
        sm.on_camera_error()
        sm.on_reset()
        assert sm.state == AppState.IDLE


class TestCanTransform:
    def test_false_in_idle(self, sm):
        assert not sm.can_transform()

    def test_false_in_region_selected(self, sm):
        sm.on_region_selected()
        assert not sm.can_transform()

    def test_true_in_transform_active(self, sm):
        sm.on_region_selected()
        sm.on_snap()
        assert sm.can_transform()

    def test_false_after_second_snap(self, sm):
        sm.on_region_selected()
        sm.on_snap()
        sm.on_snap()
        assert not sm.can_transform()


class TestHasRegion:
    def test_false_in_idle(self, sm):
        assert not sm.has_region()

    def test_true_in_region_selected(self, sm):
        sm.on_region_selected()
        assert sm.has_region()

    def test_true_in_transform_active(self, sm):
        sm.on_region_selected()
        sm.on_snap()
        assert sm.has_region()
