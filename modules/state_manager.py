"""
modules/state_manager.py — Application state machine for SnapToon.

Tracks the five possible application states and enforces valid transitions.
"""

import logging
from enum import Enum

logger = logging.getLogger(__name__)


class AppState(Enum):
    IDLE = "IDLE"
    REGION_SELECTED = "REGION_SELECTED"
    TRANSFORM_ACTIVE = "TRANSFORM_ACTIVE"
    HAND_NOT_DETECTED = "HAND_NOT_DETECTED"
    CAMERA_ERROR = "CAMERA_ERROR"


class StateManager:
    """
    Controls the application lifecycle state.

    The 'previous_state' field lets HAND_NOT_DETECTED restore the state
    that was active before the hand was lost.
    """

    def __init__(self) -> None:
        self._state = AppState.IDLE
        self._previous: AppState = AppState.IDLE
        logger.info("StateManager initialised in IDLE")

    # ── Read-only property ────────────────────────────────────────────────────

    @property
    def state(self) -> AppState:
        return self._state

    # ── Event handlers ────────────────────────────────────────────────────────

    def on_region_selected(self) -> None:
        """Call when the user completes a valid region selection."""
        if self._state in (AppState.IDLE, AppState.REGION_SELECTED, AppState.HAND_NOT_DETECTED):
            self._transition(AppState.REGION_SELECTED)
        # If TRANSFORM_ACTIVE, selecting a new region keeps the transform active —
        # the caller is responsible for handling that case.

    def on_region_cleared(self) -> None:
        """Call when the selection is cleared (C key or new drag started)."""
        if self._state != AppState.CAMERA_ERROR:
            self._transition(AppState.IDLE)

    def on_snap(self) -> None:
        """Toggle transformation.  Only valid when a region is selected."""
        if self._state == AppState.REGION_SELECTED:
            self._transition(AppState.TRANSFORM_ACTIVE)
        elif self._state == AppState.TRANSFORM_ACTIVE:
            self._transition(AppState.REGION_SELECTED)
        else:
            logger.debug("on_snap ignored in state %s", self._state.value)

    def on_hand_lost(self) -> None:
        """Call when the hand tracker returns None."""
        if self._state not in (AppState.HAND_NOT_DETECTED, AppState.CAMERA_ERROR):
            self._previous = self._state
            self._transition(AppState.HAND_NOT_DETECTED)

    def on_hand_found(self) -> None:
        """Call when the hand tracker returns valid landmarks again."""
        if self._state == AppState.HAND_NOT_DETECTED:
            self._transition(self._previous)

    def on_camera_error(self) -> None:
        self._transition(AppState.CAMERA_ERROR)

    def on_reset(self) -> None:
        """Hard reset to IDLE."""
        self._previous = AppState.IDLE
        self._transition(AppState.IDLE)

    # ── Convenience queries ───────────────────────────────────────────────────

    def can_transform(self) -> bool:
        """True when the cartoon effect should be applied to the frame."""
        return self._state == AppState.TRANSFORM_ACTIVE

    def has_region(self) -> bool:
        return self._state in (AppState.REGION_SELECTED, AppState.TRANSFORM_ACTIVE)

    # ── Internals ─────────────────────────────────────────────────────────────

    def _transition(self, new_state: AppState) -> None:
        if new_state != self._state:
            logger.info("State: %s → %s", self._state.value, new_state.value)
            self._state = new_state
