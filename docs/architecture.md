# SnapToon — Architecture (V2–V5)

**Version:** 2.0  
**Last updated:** V2–V5 implementation

---

## Module Map

```
main.py
  │  owns the main loop, keyboard handling, and all component wiring
  │
  ├─ config/settings.py
  │    All tuneable constants (camera, snap, pinch, OF, cartoon, display, logging).
  │    Every module reads from here; nothing writes to it at runtime.
  │
  ├─ modules/camera.py              CameraManager
  │    Opens cv2.VideoCapture, reads frames, retries on failure, releases on exit.
  │
  ├─ modules/hand_tracker.py        HandTracker → HandLandmarks | None   [V2]
  │    Wraps MediaPipe Hands. Extracts thumb_tip (4), index_tip (8), middle_tip (12).
  │    Grace period: returns last good landmarks for TRACKING_GRACE_FRAMES misses
  │    before returning None.
  │
  ├─ modules/landmark_smoother.py   LandmarkSmoother → HandLandmarks | None  [V2]
  │    Applies EMA (alpha) to all 21 landmark coordinates per frame.
  │    Confidence is not smoothed. None input passes through without updating state.
  │
  ├─ modules/snap_detector.py       SnapDetector → SnapEvent | None
  │    4-state machine (IDLE→ARMED→COOLDOWN→IDLE).
  │    Monitors thumb_tip ↔ middle_tip distance.
  │
  ├─ modules/gesture_controller.py  PinchSelector → Region | None  [V2]
  │    5-state machine (IDLE→APPROACHING→PINCHED→SELECTING→CONFIRMED→IDLE).
  │    Monitors thumb_tip ↔ index_tip distance.
  │    Separation from snap detector: pinch uses index finger, snap uses middle finger.
  │    get_preview() returns in-progress region during SELECTING.
  │
  ├─ modules/region_selector.py     RegionSelector → Region | None
  │    Processes cv2 mouse callbacks. Clamps, validates, extracts crops.
  │
  ├─ modules/optical_flow_tracker.py  OpticalFlowTracker → TrackingResult | None  [V3]
  │    cv2.goodFeaturesToTrack + cv2.calcOpticalFlowPyrLK.
  │    Median displacement shifts the bounding box. Confidence = tracked/initial features.
  │    Auto-reinitialises when tracked count drops below min_features.
  │
  ├─ modules/region_manager.py      RegionManager  [V4]
  │    Ordered dict of ManagedRegion entries. Each entry has its own status
  │    (IDLE/ACTIVE/TRACKING/LOST), effect preset, tracking confidence, and optional
  │    OpticalFlowTracker. Overlap handled by insertion-order painting.
  │
  ├─ modules/cartoon_engine.py      CartoonEngine → np.ndarray
  │    Stateless: bilateral filter → grayscale → median → adaptive threshold → AND.
  │
  ├─ modules/effect_presets.py      get_preset / apply_preset  [V4]
  │    Four named CartoonConfig presets: classic, strong_edge,
  │    smooth_illustration, high_detail. Unknown name falls back to classic.
  │
  ├─ modules/state_manager.py       StateManager → AppState
  │    5-state machine: IDLE, REGION_SELECTED, TRANSFORM_ACTIVE,
  │    HAND_NOT_DETECTED, CAMERA_ERROR.
  │
  ├─ modules/renderer.py            Renderer → np.ndarray  [V2 extended]
  │    Composites display frame. Draws: region rect (colour-coded by state),
  │    gesture preview (cyan, 1px), status bar (state + FPS), keyboard legend,
  │    debug overlay (all 21 landmarks, snap distance, pinch distance + state).
  │
  └─ modules/performance_monitor.py  PerformanceMonitor → PerformanceSnapshot  [V5]
       Rolling-window FPS, per-section timing (camera, tracker, cartoon).
       Optional psutil memory reading. warn_if_slow() logs at >66 ms/frame.
```

---

## Per-Frame Data Flow

```
CameraManager.read()
      ↓ BGR frame (H×W×3 uint8)
      perf: "camera"

HandTracker.process(frame)   [grace period: returns last good for ≤3 misses]
      ↓ HandLandmarks | None
      perf: "tracker"

LandmarkSmoother.smooth(raw_landmarks)
      ↓ smoothed HandLandmarks | None

SnapDetector.update(smoothed, t)
      ↓ SnapEvent | None           [thumb ↔ middle finger]

PinchSelector.update(smoothed, t)  [if gesture_mode]
      ↓ Region | None              [thumb ↔ index finger]

RegionSelector.handle_mouse(...)   [via cv2 callback, any thread]
      ↓ Region | None              [mouse drag]

[Region source arbitration]
  gesture_region is not None → current_region = gesture_region
  mouse_region changed       → current_region = mouse_region
  otherwise                  → current_region unchanged

StateManager
  on_hand_found() / on_hand_lost()
  on_region_selected() / on_region_cleared()
  on_snap()         ← if SnapEvent and region exists
  keyboard events   ← Space, C, R

OpticalFlowTracker.update(frame)   [if tracking_enabled and region exists]
      ↓ TrackingResult → updates current_region
      perf: "tracker"

RegionManager.update_tracking(frame)
      ↓ updates all TRACKING managed regions

[Cartoon rendering]
  if state.can_transform() and current_region:
      apply_preset(roi, active_preset) → display_frame ROI
      perf: "cartoon"
  for each region_manager.active_regions():
      apply_preset(roi, mr.effect_preset) → display_frame ROI

Renderer.render(display_frame, ...)
      ↓ display frame with overlay

cv2.imshow()
PerformanceMonitor.end_frame()
```

---

## Gesture Separation

The two gesture detectors monitor different finger pairs to prevent interference:

| Detector | Finger pair | Purpose |
|---|---|---|
| SnapDetector | thumb_tip ↔ middle_tip (landmarks 4, 12) | Toggle cartoon effect |
| PinchSelector | thumb_tip ↔ index_tip (landmarks 4, 8) | Select region |

A snap will not trigger a pinch selection, and vice versa.

---

## State Machines

### AppState (StateManager)
```
IDLE ←──────────────────────────── on_reset / on_region_cleared
  │
  ├─ on_region_selected ──→ REGION_SELECTED
  │                               │
  │                    on_snap ───┤─── on_snap ──→ TRANSFORM_ACTIVE
  │                               │
  │          on_region_cleared ───┘
  │
  ├─ any ──→ HAND_NOT_DETECTED ──→ (restores previous state on_hand_found)
  └─ any ──→ CAMERA_ERROR
```

### SnapDetector (_DetectorState)
```
IDLE → ARMED (dist < proximity_threshold)
ARMED → IDLE (timeout or dist separation too small)
ARMED → COOLDOWN (valid snap: dist > threshold + min_movement within window)
COOLDOWN → IDLE (after cooldown period; falls through to arm on same frame)
```

### PinchSelector (_PinchState)
```
IDLE → APPROACHING (dist < proximity_threshold)
APPROACHING → IDLE (dist ≥ threshold: finger separated)
APPROACHING → PINCHED (confirmation_frames consecutive approaching frames)
PINCHED → SELECTING (anchor locked immediately)
SELECTING → CONFIRMED (dist > release_threshold)
CONFIRMED → IDLE (emits Region; starts cooldown)
any → IDLE (hand lost or during cooldown)
```

---

## Multi-Region Model (V4)

```
RegionManager
  ├─ ManagedRegion {id, region, status, effect_preset, tracking_confidence, tracker}
  ├─ ManagedRegion {…}
  └─ …

Status transitions:
  IDLE ↔ ACTIVE        (toggle_active)
  IDLE/ACTIVE → TRACKING  (toggle_tracking with valid frame)
  TRACKING → IDLE      (toggle_tracking again)
  TRACKING → LOST      (update_tracking: confidence < min_confidence)
```

Overlap rule: active regions are rendered in insertion order. Later regions paint over earlier ones. This is deterministic and documented.

---

## Key Technical Decisions (V2–V5)

| Decision | Choice | Rationale |
|---|---|---|
| Pinch uses index finger | landmark 8, not middle 12 | Prevents snap/pinch interference |
| Grace period in HandTracker | 3 missed frames before returning None | Reduces false HAND_NOT_DETECTED transitions from MediaPipe jitter |
| EMA smoothing before all detectors | alpha=0.4 | Reduces landmark jitter without introducing visible lag |
| Optical flow: median displacement | Not homography | Homography requires more stable features and suits planar textures only; median shift is safer for general use |
| Multi-region: insertion-order painting | Deterministic overlap | Simple, predictable, testable |
| Effect presets: stateless CartoonEngine per call | No shared mutable state | Safe for multi-region, easy to test |
| Performance monitor: soft psutil dep | Falls back to 0.0 | Keeps requirements minimal |
| Gesture mode toggle (G key) | On by default, toggleable | Users who only want mouse selection can disable gesture mode |

---

## Performance Considerations

- Bilateral filter is the slowest step per region. `smooth_illustration` preset (d=15, 3 iterations) is ~4× slower than `high_detail` (d=5, 1 iteration) on the same ROI.
- Optical flow tracks features in the full frame; cartoon transform processes only the ROI.
- Each managed region incurs a full cartoon transform per frame when active.
- Hand tracking runs on the full frame every frame; `LANDMARK_SMOOTH_ALPHA` does not affect tracking cost.
- If FPS falls below 15 FPS: reduce `BILATERAL_ITERATIONS` to 1, or disable managed regions temporarily.
- `perf_monitor.warn_if_slow(66)` logs a warning on frames that exceed the 15 FPS budget.

---

## Testing Strategy

| Test file | Scope | Tests |
|---|---|---|
| test_cartoon_engine.py | Shape, channels, mutation, visual diff | 13 |
| test_effect_presets.py | All presets, fallback, apply_preset | 26 |
| test_gesture_controller.py | State machine, confirmation, cooldown, hand loss | 26 |
| test_landmark_smoother.py | EMA, mutation, None handling, alpha edge cases | 19 |
| test_optical_flow_tracker.py | Init, update, failure, reset, edge cases | 15 |
| test_performance_monitor.py | FPS, sections, memory, warn_if_slow | 22 |
| test_region_manager.py | CRUD, toggle, bulk ops, overlap, tracking | 26 |
| test_region_selector.py | Drag directions, clamping, rejection, extract | 18 |
| test_snap_detector.py | Arm/fire, cooldown, false-positives, reset | 13 |
| test_state_manager.py | All transitions, can_transform, has_region | 24 |
| **Total** | | **202** |

All tests run without a physical webcam using synthetic BGR arrays and simulated landmark sequences.
