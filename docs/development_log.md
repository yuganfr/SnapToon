# SnapToon — Development Log

---

## Session 1 — V1 Foundation

### Environment
- Python 3.14 is the system default but MediaPipe has no 3.14 wheel.
- Python 3.11.16 available via uv at `C:\Users\91779\.local\bin\python3.11.exe`.
- Venv created at `d:\SnapToon\venv`.
- NumPy 2.4.6 / OpenCV 4.11.0 / MediaPipe 0.10.18 — all import correctly.

### V1 decisions
| Decision | Rationale |
|---|---|
| `max_num_hands=1` | V1 scope; reduces cost |
| `BILATERAL_ITERATIONS=2` | Good cartoon look at 640×480 |
| `MIN_REGION_AREA=400` | Smaller regions produce noisy output |
| `cv2.CAP_DSHOW` → fallback | Fastest backend on Windows |

### V1 bug fixed
**Bug:** `SnapDetector._step` dropped the arm event on the frame cooldown expired.  
**Fix:** Fall through to IDLE processing on the COOLDOWN→IDLE transition frame.

### V1 test results
67/67 passed.

---

## Session 2 — V2–V5 Implementation

### V2: Gesture-Controlled Selection

**New modules:** `gesture_controller.py`, `landmark_smoother.py`  
**Extended:** `hand_tracker.py`, `renderer.py`, `config/settings.py`

Key decisions:
- Pinch uses thumb ↔ index (landmark 8), snap uses thumb ↔ middle (landmark 12). This prevents the two detectors from interfering.
- Grace period of 3 missed frames before HandTracker returns None. Reduces false HAND_NOT_DETECTED state transitions caused by MediaPipe jitter.
- EMA smoothing (alpha=0.4) applied to all 21 landmarks before any detector sees them. Confidence is not smoothed.
- Pinch confirmation requires 3 consecutive approaching frames. Prevents accidental selection from momentary closeness.
- `PinchSelector.get_preview()` returns the in-progress region during SELECTING for live visual feedback.

### V3: Optical Flow Tracking

**New module:** `optical_flow_tracker.py`

Key decisions:
- Lucas-Kanade sparse flow with median displacement. Homography was considered and rejected: it requires stable planar texture and fails on deformable subjects, people, or feature-poor regions.
- Confidence = tracked_points / initial_points. Failure at < 0.3.
- Automatic feature re-extraction when tracked count drops below `min_features` (5).
- Region clamped to frame after each shift. Rejects region if area falls below `MIN_REGION_AREA`.
- `TRACKING_ENABLED_DEFAULT = False`. User enables with T key. This prevents surprise region drift on first launch.

### V4: Multi-Region and Effect Presets

**New modules:** `region_manager.py`, `effect_presets.py`

Key decisions:
- `RegionManager` uses an ordered dict: insertion-order overlap is deterministic.
- Four presets: classic (default), strong_edge, smooth_illustration, high_detail.
- `apply_preset` constructs a `CartoonEngine` per call. CartoonEngine is stateless and cheap to construct, so this avoids shared mutable state and simplifies multi-region correctness.
- Managed regions are independent of the working region. The user can maintain a persistent working region (snap to toggle) while also managing a separate collection of always-active regions.

### V5: Performance, Reliability and Polish

**New module:** `performance_monitor.py`

Key decisions:
- psutil is a soft dependency — falls back to 0.0 for memory if not installed.
- `warn_if_slow(66)` uses a 66 ms threshold (≈15 FPS). Warns in log but does not degrade the application.
- P key prints a full snapshot to the console at any time.
- `LANDMARK_SMOOTH_ALPHA` in settings.py controls jitter reduction without code changes.

### Session 2 test results
202/202 passed (3.21–4.27 s run time).

---

## Manual Testing Checklist (requires physical webcam)

| AC | Criterion | Status |
|---|---|---|
| AC-01 | Application launches | ⬜ Pending |
| AC-02 | Webcam shows live video | ⬜ Pending |
| AC-03 | Mouse drag creates selection | ⬜ Pending |
| AC-04 | Tiny drag rejected | ⬜ Pending |
| AC-05 | D key shows landmarks | ⬜ Pending |
| AC-06 | Snap gesture toggles effect | ⬜ Pending |
| AC-07 | Space key toggles effect | ⬜ Pending |
| AC-08 | Only selected region changes | ⬜ Pending |
| AC-09 | Pixels outside selection unchanged | ⬜ Pending |
| AC-10 | Second snap restores original | ⬜ Pending |
| AC-11 | Camera unavailable reported gracefully | ⬜ Pending |
| AC-12 | 10-minute run without crash | ⬜ Pending |
| AC-13 | FPS visible and updating | ⬜ Pending |
| AC-14 | README documents setup | ✅ Done |
| V2-01 | Pinch gesture selects region | ⬜ Pending |
| V2-02 | Pinch preview (cyan rect) visible during drag | ⬜ Pending |
| V2-03 | Mouse selection still works with G mode on | ⬜ Pending |
| V2-04 | Tracking loss grace period holds selection | ⬜ Pending |
| V3-01 | T key starts optical flow tracking | ⬜ Pending |
| V3-02 | Region follows moderate movement | ⬜ Pending |
| V3-03 | Tracking failure detected and reinitialised | ⬜ Pending |
| V4-01 | N key adds region to manager | ⬜ Pending |
| V4-02 | Multiple regions cartoon independently | ⬜ Pending |
| V4-03 | E key cycles presets visibly | ⬜ Pending |
| V4-04 | A/Z activate/deactivate all | ⬜ Pending |
| V5-01 | P key prints performance snapshot | ⬜ Pending |
| V5-02 | FPS > 15 at 640×480 with one active region | ⬜ Pending |
| V5-03 | Debug overlay shows all V2–V5 info | ⬜ Pending |

### Threshold tuning guidance

After running with D key, record:
- Thumb-to-middle distance during normal movement (not snapping): ___
- Thumb-to-middle at closest approach during snap: ___
- Thumb-to-index distance during normal movement: ___
- Thumb-to-index at pinch: ___

Adjust in `config/settings.py`:
- `SNAP_PROXIMITY_THRESHOLD` (default 0.12)
- `PINCH_PROXIMITY_THRESHOLD` (default 0.08)

---

## Known Limitations

| Area | Limitation |
|---|---|
| Optical flow | Fails on feature-poor regions (solid colours, smooth walls). Reinitialisation may loop. |
| Pinch selection | Accuracy depends on camera angle and hand size. The 20×20 px minimum may clip very small pinch drags. |
| Multi-region | Each active region incurs a full bilateral filter per frame. Three regions of `smooth_illustration` preset may drop below 15 FPS on slower hardware. |
| Snap detection | Not acoustic. Relies on visual finger proximity + separation. Poor performance in strong backlight. |
| MediaPipe | Python 3.11 only. Version 0.10.18 may have minor API differences from 0.10.14 described in the original PRD; behaviour is functionally identical. |
