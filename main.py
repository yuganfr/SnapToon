"""
main.py — SnapToon application entry point (V2–V5).

Coordinates all modules and runs the main processing loop.

Keyboard controls
─────────────────
  Mouse drag   — select region (always available)
  Snap gesture — toggle cartoon effect on/off
  SPACE        — toggle cartoon effect manually
  G            — toggle gesture-based selection (pinch) on/off
  T            — toggle optical flow tracking for the active region
  E            — cycle through effect presets (classic → strong_edge → …)
  N            — add current region to multi-region manager
  X            — remove last region from multi-region manager
  A            — activate all managed regions
  Z            — deactivate all managed regions
  C            — clear the current working selection
  R            — reset all state
  D            — toggle debug overlay
  P            — print performance snapshot to console
  Q / ESC      — exit
"""

import logging
import os
import sys
import time
from typing import Optional

import cv2

from config.settings import (
    WINDOW_NAME,
    LOG_FILE,
    LOG_LEVEL,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    TRACKING_ENABLED_DEFAULT,
)
from modules.camera import CameraManager
from modules.cartoon_engine import CartoonEngine
from modules.effect_presets import apply_preset, PRESET_NAMES, ALL_EFFECT_NAMES
from modules.style_engine import StyleEngine, STYLE_LABELS
from modules.gesture_controller import PinchSelector
from modules.hand_tracker import HandTracker
from modules.landmark_smoother import LandmarkSmoother
from modules.optical_flow_tracker import OpticalFlowTracker
from modules.performance_monitor import PerformanceMonitor
from modules.region_manager import RegionManager, RegionStatus
from modules.region_selector import RegionSelector, Region
from modules.renderer import Renderer
from modules.snap_detector import SnapDetector
from modules.state_manager import StateManager, AppState


# ── Logging ───────────────────────────────────────────────────────────────────

def _setup_logging() -> None:
    os.makedirs("logs", exist_ok=True)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    try:
        handlers.append(logging.FileHandler(LOG_FILE, encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=handlers,
    )


logger = logging.getLogger(__name__)

_KEYBOARD_HELP = (
    "SPACE: toggle | G: gesture sel | T: tracking | E: preset | "
    "N: add region | X: rm region | A: activate all | Z: deactivate all | "
    "C: clear | R: reset | D: debug | P: perf | Q/ESC: quit"
)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    _setup_logging()
    logger.info("SnapToon V2–V5 starting")

    # ── Component initialisation ──────────────────────────────────────────────
    camera          = CameraManager()
    tracker         = HandTracker()
    smoother        = LandmarkSmoother()
    snap_detector   = SnapDetector()
    pinch_selector  = PinchSelector(frame_w=FRAME_WIDTH, frame_h=FRAME_HEIGHT)
    mouse_selector  = RegionSelector(frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)
    cartoon_engine  = CartoonEngine()
    style_engine    = StyleEngine()      # shared instance — caches the ONNX model
    state           = StateManager()
    renderer        = Renderer(frame_width=FRAME_WIDTH, frame_height=FRAME_HEIGHT)
    region_manager  = RegionManager(frame_w=FRAME_WIDTH, frame_h=FRAME_HEIGHT)
    of_tracker      = OpticalFlowTracker()
    perf_monitor    = PerformanceMonitor(window=30)

    # ── Application flags ─────────────────────────────────────────────────────
    debug_mode:        bool          = False
    gesture_mode:      bool          = True    # G key toggles pinch selection
    tracking_enabled:  bool          = TRACKING_ENABLED_DEFAULT
    current_region:    Optional[Region] = None  # the working selection
    _last_region:      Optional[Region] = None  # for state-sync change detection
    active_preset_idx: int           = 0        # index into ALL_EFFECT_NAMES
    last_managed_id:   Optional[str] = None     # most recently added managed region

    # Pre-load the ONNX model in the background so the first anime frame isn't slow
    if style_engine.is_neural_available():
        style_engine.preload_neural()
        logger.info("AnimeGAN model pre-loaded")

    # Open camera
    if not camera.start():
        logger.error("Camera unavailable — exiting")
        print(
            "\nERROR: Cannot open webcam.\n"
            "Check the camera is connected and not in use by another application.\n"
        )
        return 1

    # Create window and register mouse callback
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, mouse_selector.handle_mouse)
    logger.info("Main loop starting")
    print(f"\nSnapToon running — {_KEYBOARD_HELP}")

    try:
        while True:
            perf_monitor.begin_frame()

            # ── 1. Capture ────────────────────────────────────────────────────
            frame = camera.read()
            if frame is None:
                logger.error("Frame read failed")
                state.on_camera_error()
                break
            perf_monitor.end_section("camera")

            # ── 2. Hand tracking + smoothing ──────────────────────────────────
            raw_landmarks = tracker.process(frame)
            landmarks     = smoother.smooth(raw_landmarks)

            if landmarks is not None:
                state.on_hand_found()
            else:
                state.on_hand_lost()
            perf_monitor.end_section("tracker")

            now = time.perf_counter()

            # ── 3. Snap detection (uses thumb + middle finger) ─────────────────
            snap_event = snap_detector.update(landmarks, now)

            # ── 4. Pinch gesture selection (uses thumb + index finger) ────────
            gesture_region: Optional[Region] = None
            if gesture_mode:
                gesture_region = pinch_selector.update(landmarks, now)

            # ── 5. Determine working region ───────────────────────────────────
            # Mouse selection takes priority when actively dragging; otherwise
            # whichever source fired most recently wins.
            mouse_region = mouse_selector.get_region()

            if gesture_region is not None:
                # Fresh gesture selection — adopt it
                current_region = gesture_region
                logger.info("Region set by gesture: %s", current_region)
            elif mouse_region is not None and mouse_region != _last_region:
                # Mouse selection changed
                current_region = mouse_region

            # Sync state machine whenever the working region changes
            if current_region != _last_region:
                if current_region is not None:
                    state.on_region_selected()
                else:
                    state.on_region_cleared()
                _last_region = current_region

            # ── 6. Toggle on snap ─────────────────────────────────────────────
            if snap_event is not None and current_region is not None:
                logger.info("Snap (conf=%.2f) → toggling state", snap_event.confidence)
                state.on_snap()

            # ── 7. Optical flow tracking for the working region ───────────────
            if tracking_enabled and current_region is not None:
                if not of_tracker.is_initialized():
                    of_tracker.initialize(frame, current_region)
                else:
                    result = of_tracker.update(frame)
                    if result is not None:
                        if result.is_valid:
                            current_region = result.region
                            _last_region   = current_region
                        else:
                            logger.info(
                                "OF tracking failure (conf=%.2f) — reinitialising",
                                result.confidence,
                            )
                            of_tracker.initialize(frame, current_region)
            perf_monitor.end_section("tracker")

            # ── 8. Update multi-region tracking ───────────────────────────────
            region_manager.update_tracking(frame)

            # ── 9. Build display frame ────────────────────────────────────────
            display_frame = frame.copy()
            active_preset = ALL_EFFECT_NAMES[active_preset_idx]

            # Apply cartoon to the working region (single-region, V1-compatible mode)
            if state.can_transform() and current_region is not None:
                r = current_region
                roi = frame[r.y1:r.y2, r.x1:r.x2]
                if roi.size > 0:
                    try:
                        # Route through StyleEngine for AI styles, apply_preset for cartoon
                        from modules.style_engine import STYLE_NAMES as _STYLE_NAMES
                        if active_preset in _STYLE_NAMES:
                            cartoon_roi = style_engine.transform(roi, active_preset)
                        else:
                            cartoon_roi = apply_preset(roi, active_preset)
                        display_frame[r.y1:r.y2, r.x1:r.x2] = cartoon_roi
                    except Exception:
                        logger.exception("Transform failed on working region")
            perf_monitor.end_section("cartoon")

            # Apply cartoon for each active managed region (V4 multi-region)
            for mr in region_manager.active_regions():
                r = mr.region
                roi = frame[r.y1:r.y2, r.x1:r.x2]
                if roi.size > 0:
                    try:
                        cartoon_roi = apply_preset(roi, mr.effect_preset)
                        display_frame[r.y1:r.y2, r.x1:r.x2] = cartoon_roi
                    except Exception:
                        logger.exception("Cartoon transform failed on managed region %s", mr.id)
            perf_monitor.end_section("cartoon")

            # ── 10. Render overlay ────────────────────────────────────────────
            fps           = perf_monitor.fps()
            in_progress   = mouse_selector.get_in_progress()
            gesture_prev  = pinch_selector.get_preview() if gesture_mode else None
            pinch_st      = pinch_selector.state_name    if gesture_mode else ""

            # Draw managed-region outlines on top
            for mr in region_manager.all_regions():
                color = (0, 255, 60) if mr.status == RegionStatus.ACTIVE else (100, 100, 255)
                if mr.status == RegionStatus.LOST:
                    color = (0, 0, 200)
                cv2.rectangle(
                    display_frame,
                    (mr.region.x1, mr.region.y1),
                    (mr.region.x2, mr.region.y2),
                    color, 1,
                )
                cv2.putText(
                    display_frame,
                    f"{mr.effect_preset[:4]} {mr.tracking_confidence:.1f}",
                    (mr.region.x1 + 2, mr.region.y1 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
                )

            output = renderer.render(
                frame=display_frame,
                region=current_region,
                in_progress_region=in_progress,
                state=state.state,
                landmarks=landmarks,
                fps=fps,
                debug=debug_mode,
                gesture_preview=gesture_prev,
                pinch_state=pinch_st,
            )

            # Extra debug lines (V5)
            if debug_mode:
                snap = perf_monitor.snapshot()
                active_name = ALL_EFFECT_NAMES[active_preset_idx]
                label = STYLE_LABELS.get(active_name, active_name)
                cv2.putText(
                    output,
                    f"effect:{label}  regions:{region_manager.count()}"
                    f"  track:{'ON' if tracking_enabled else 'OFF'}"
                    f"  gesture:{'ON' if gesture_mode else 'OFF'}"
                    f"  mem:{snap.memory_mb:.0f}MB",
                    (6, FRAME_HEIGHT - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (200, 200, 200), 1, cv2.LINE_AA,
                )

            cv2.imshow(WINDOW_NAME, output)
            perf_monitor.end_frame()
            perf_monitor.warn_if_slow(threshold_ms=66.0)   # ~15 FPS budget

            # ── 11. Keyboard input ────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                logger.info("User exit")
                break

            elif key == ord(" "):
                if current_region is not None:
                    state.on_snap()
                    logger.info("Manual toggle via Space")

            elif key in (ord("c"), ord("C")):
                mouse_selector.clear()
                current_region = None
                _last_region   = None
                of_tracker.reset()
                state.on_region_cleared()
                logger.info("Selection cleared")

            elif key in (ord("r"), ord("R")):
                mouse_selector.clear()
                snap_detector.reset()
                pinch_selector.reset()
                of_tracker.reset()
                smoother.reset()
                state.on_reset()
                current_region = None
                _last_region   = None
                logger.info("Full reset")

            elif key in (ord("d"), ord("D")):
                debug_mode = not debug_mode
                logger.info("Debug mode: %s", debug_mode)

            elif key in (ord("g"), ord("G")):
                gesture_mode = not gesture_mode
                if not gesture_mode:
                    pinch_selector.reset()
                logger.info("Gesture selection: %s", gesture_mode)

            elif key in (ord("t"), ord("T")):
                # Toggle optical flow tracking for the working region
                if current_region is not None:
                    if of_tracker.is_initialized():
                        of_tracker.reset()
                        tracking_enabled = False
                        logger.info("OF tracking disabled")
                    else:
                        ok = of_tracker.initialize(frame, current_region)
                        tracking_enabled = ok
                        logger.info("OF tracking %s", "started" if ok else "failed to start")
                else:
                    logger.info("T key: no region selected to track")

            elif key in (ord("e"), ord("E")):
                active_preset_idx = (active_preset_idx + 1) % len(ALL_EFFECT_NAMES)
                name = ALL_EFFECT_NAMES[active_preset_idx]
                label = STYLE_LABELS.get(name, name)
                logger.info("Preset → %s", name)
                print(f"  Effect: {label}")

            elif key in (ord("n"), ord("N")):
                # Add the current working region to the multi-region manager
                if current_region is not None:
                    rid = region_manager.add_region(current_region, ALL_EFFECT_NAMES[active_preset_idx])
                    if rid:
                        last_managed_id = rid
                        logger.info("Added managed region %s", rid)
                    else:
                        logger.info("Region too small to add")
                else:
                    logger.info("N key: no region to add")

            elif key in (ord("x"), ord("X")):
                # Remove the most recently added managed region
                if last_managed_id is not None:
                    removed = region_manager.remove_region(last_managed_id)
                    logger.info("Removed managed region %s: %s", last_managed_id, removed)
                    last_managed_id = None
                elif region_manager.count() > 0:
                    # Remove the last one in insertion order
                    last = region_manager.all_regions()[-1]
                    region_manager.remove_region(last.id)
                    logger.info("Removed last managed region %s", last.id)

            elif key in (ord("a"), ord("A")):
                region_manager.activate_all()
                logger.info("All managed regions activated")

            elif key in (ord("z"), ord("Z")):
                region_manager.deactivate_all()
                logger.info("All managed regions deactivated")

            elif key in (ord("p"), ord("P")):
                snap = perf_monitor.snapshot()
                active_name = ALL_EFFECT_NAMES[active_preset_idx]
                print(
                    f"\n── Performance Snapshot ──────────────────\n"
                    f"  FPS:            {snap.fps:.1f}\n"
                    f"  Frame time:     {snap.frame_time_ms:.1f} ms\n"
                    f"  Tracker time:   {snap.tracker_time_ms:.1f} ms\n"
                    f"  Cartoon time:   {snap.cartoon_time_ms:.1f} ms\n"
                    f"  Pipeline total: {snap.total_pipeline_ms:.1f} ms\n"
                    f"  Memory (RSS):   {snap.memory_mb:.1f} MB\n"
                    f"  Effect:         {STYLE_LABELS.get(active_name, active_name)}\n"
                    f"  Managed regions:{region_manager.count()}\n"
                    f"  Tracking:       {'ON' if tracking_enabled else 'OFF'}\n"
                    f"  Gesture mode:   {'ON' if gesture_mode else 'OFF'}\n"
                )

    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt")
    finally:
        logger.info("Shutting down")
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()
        logger.info("SnapToon exited cleanly")

    return 0


if __name__ == "__main__":
    sys.exit(main())
