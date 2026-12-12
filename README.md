# SnapToon

Gesture-Controlled Spatial 2D Cartoon Transformation System  
**Version:** 2–5 (V1 baseline preserved)

SnapToon uses your laptop webcam to let you select any rectangular region of the
visible scene and transform it into a cartoon-style 2D image in real time.
A finger-snap gesture activates or deactivates the effect.
You can also select regions using a pinch gesture, track selected regions with
optical flow, manage multiple independent regions simultaneously, and switch
between four named cartoon effect presets.

---

## Requirements

| Requirement | Version |
|---|---|
| Python | 3.11 |
| Operating system | Windows 10 / 11 |
| Webcam | Any DirectShow-compatible webcam |
| GPU | Optional — application runs on CPU; NVIDIA GTX 1650 provides no mandatory acceleration |

> **Note:** Python 3.14 is not supported. MediaPipe requires Python ≤ 3.11.

---

## Setup

### 1. Create the virtual environment

```powershell
cd d:\SnapToon
C:\Users\<you>\.local\bin\python3.11.exe -m venv venv
```

### 2. Activate

```powershell
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Run

```powershell
python main.py
```

---

## Controls

| Input | Action |
|---|---|
| **Mouse drag** | Select a rectangular region |
| **Snap gesture** | Toggle cartoon effect on selected region |
| **Pinch gesture** | Select a region by pinching, dragging, and releasing (G mode) |
| Space | Toggle cartoon effect manually |
| G | Toggle gesture-based (pinch) selection on/off |
| T | Toggle optical flow tracking for the current region |
| E | Cycle through effect presets (classic → strong_edge → smooth_illustration → high_detail) |
| N | Add the current region to the multi-region manager |
| X | Remove the most recently added managed region |
| A | Activate all managed regions (apply effect) |
| Z | Deactivate all managed regions |
| C | Clear the current working selection |
| R | Full reset |
| D | Toggle debug overlay (landmarks, distances, pinch state, perf info) |
| P | Print a performance snapshot to the console |
| Q / ESC | Exit |

---

## How to use

### Basic use (V1 workflow, unchanged)
1. Launch — the webcam window opens.
2. Click and drag to select a region. It highlights in amber.
3. Snap your fingers (thumb + middle finger) or press **Space** to activate the cartoon effect. The region turns green.
4. Snap or press **Space** again to restore the original view.

### Gesture selection (V2)
1. With **G mode on** (default), bring your thumb and index finger together (pinch).
2. Hold the pinch for 3 consecutive frames — the anchor is locked.
3. Move your index finger to define the other corner.
4. Release the pinch to confirm the region. It appears in cyan while in progress.
5. The working region is now set; snap to activate the effect as usual.

### Optical flow tracking (V3)
1. Select a region and press **T** to start tracking.
2. Move the tracked object — the selection rectangle follows it.
3. Press **T** again to stop tracking. The region stays at its last position.
4. If tracking fails (too few features), it reinitialises automatically.

### Multi-region management (V4)
1. Select a region, choose a preset with **E**, then press **N** to add it to the manager.
2. Repeat to add more regions with different presets.
3. Press **A** to cartoon all managed regions simultaneously.
4. Press **Z** to turn them all off. Press **X** to remove the last one.
5. Each managed region is outlined in its own colour and labelled with its preset.

### Effect presets and AI styles (E key cycles all 11)

| Name | Type | Character |
|---|---|---|
| `classic` | Cartoon | Moderate smoothing, balanced edges |
| `strong_edge` | Cartoon | Same smoothing, sharper edge lines |
| `smooth_illustration` | Cartoon | Heavy smoothing, watercolour-like |
| `high_detail` | Cartoon | Light smoothing, fine edges preserved |
| `pencil_sketch` | OpenCV artistic | Greyscale hand-drawn pencil look |
| `colour_sketch` | OpenCV artistic | Colour pencil drawing |
| `watercolour` | OpenCV artistic | Soft paint stylization |
| `oil_painting` | OpenCV artistic | Chunky brushstroke texture |
| `detail_enhance` | OpenCV artistic | HDR pop-art sharpening |
| `edge_preserve` | OpenCV artistic | Smooth illustration with edges |
| `anime` | AI — AnimeGANv2 | Neural anime/cartoon style (requires model file) |

The first four are pure OpenCV and always available. The OpenCV artistic styles (`pencil_sketch` through `edge_preserve`) use `cv2.pencilSketch`, `cv2.stylization`, `cv2.xphoto.oilPainting`, `cv2.detailEnhance` and `cv2.edgePreservingFilter` — all included in `opencv-contrib-python`, no extra install needed.

The `anime` style uses an AnimeGANv2 ONNX model (~8 MB) run via `cv2.dnn` on CPU. If the model file is present at `assets/models/animegan_face_paint.onnx` it is loaded automatically on startup. If it is absent, pressing **E** to reach `anime` falls back to watercolour with a log warning.

**To download the model manually:**
```powershell
Invoke-WebRequest `
  -Uri "https://huggingface.co/akhaliq/AnimeGANv2-ONNX/resolve/main/face_paint_512_v2_0.onnx" `
  -OutFile "assets\models\animegan_face_paint.onnx"
```
*(The model is already downloaded if you followed the standard setup.)*

### Debug overlay (V5)
Press **D** to see:
- Hand landmarks as coloured dots
- Thumb-to-middle distance (snap detector)
- Thumb-to-index distance and pinch state
- Current frame state and FPS
- Preset, region count, tracking and gesture mode status
- Memory usage (if psutil is installed)

Press **P** at any time to print a detailed performance snapshot to the console.

---

## Configuration

All tuneable parameters are in `config/settings.py`.

### Key gesture thresholds

| Parameter | Default | Effect |
|---|---|---|
| `SNAP_PROXIMITY_THRESHOLD` | 0.12 | How close thumb-to-middle must come to arm the snap detector |
| `SNAP_MIN_MOVEMENT` | 0.045 | Minimum separation after snap contact |
| `SNAP_COOLDOWN` | 1.0 s | Pause before the snap detector can fire again |
| `PINCH_PROXIMITY_THRESHOLD` | 0.08 | How close thumb-to-index must come to start a pinch selection |
| `PINCH_CONFIRMATION_FRAMES` | 3 | Consecutive frames required to lock the pinch anchor |
| `PINCH_COOLDOWN` | 0.8 s | Pause after a pinch selection completes |
| `LANDMARK_SMOOTH_ALPHA` | 0.4 | EMA smoothing factor (0 = frozen, 1 = no smoothing) |
| `TRACKING_GRACE_FRAMES` | 3 | Frames of hand-loss before returning None |

Turn on **D** (debug) to watch the live distance values and tune accordingly.

---

## Running the tests

```powershell
venv\Scripts\python.exe -m pytest tests/ -v
```

**202 tests, all passing.** No webcam required.

---

## Project structure

```
SnapToon/
├── main.py                        Application entry point (V2–V5 pipeline)
├── requirements.txt               Pinned dependencies
├── README.md
├── config/
│   └── settings.py                All configurable constants
├── modules/
│   ├── camera.py                  Webcam management
│   ├── cartoon_engine.py          Bilateral + edge cartoon pipeline
│   ├── effect_presets.py          Cartoon presets + style dispatch  [V4+]
│   ├── style_engine.py            OpenCV artistic + AnimeGAN AI styles
│   ├── gesture_controller.py      Pinch gesture region selector     [V2]
│   ├── hand_tracker.py            MediaPipe hands + grace period    [V2]
│   ├── landmark_smoother.py       EMA landmark smoothing            [V2]
│   ├── optical_flow_tracker.py    Lucas-Kanade region tracking      [V3]
│   ├── performance_monitor.py     FPS / timing / memory monitor     [V5]
│   ├── region_manager.py          Multi-region collection           [V4]
│   ├── region_selector.py         Mouse-driven region selection
│   ├── renderer.py                Display overlay compositor        [V2 extended]
│   ├── snap_detector.py           Temporal snap gesture state machine
│   └── state_manager.py           Application lifecycle state machine
├── tests/
│   ├── test_cartoon_engine.py      13 tests
│   ├── test_effect_presets.py      26 tests  [V4]
│   ├── test_gesture_controller.py  26 tests  [V2]
│   ├── test_landmark_smoother.py   19 tests  [V2]
│   ├── test_optical_flow_tracker.py 15 tests [V3]
│   ├── test_performance_monitor.py  22 tests [V5]
│   ├── test_region_manager.py       26 tests [V4]
│   ├── test_region_selector.py      18 tests
│   ├── test_snap_detector.py        13 tests
│   ├── test_state_manager.py        24 tests
│   └── test_style_engine.py         53 tests  (anime skipped if model absent)
├── docs/
│   ├── architecture.md
│   └── development_log.md
├── assets/
└── logs/
```

---

## Known limitations and manual testing status

All 202 automated tests pass. The following require a physical webcam and have **not** been hardware-validated in the development environment:

- Webcam capture and frame display
- Hand landmark detection quality
- Snap gesture sensitivity under real lighting
- Pinch gesture selection accuracy
- Optical flow tracking on real moving objects
- Multi-region rendering on live video
- 10-minute continuous stability
- Camera disconnect/reconnect behaviour

See `docs/development_log.md` for the full acceptance-criteria checklist.

**If gestures are unreliable:** use the **D** key to observe live distances, then adjust `SNAP_PROXIMITY_THRESHOLD` / `PINCH_PROXIMITY_THRESHOLD` in `config/settings.py`.

**If FPS drops below 15:** reduce `BILATERAL_ITERATIONS` from 2 to 1, or change `CAMERA_INDEX` if another camera is interfering.
