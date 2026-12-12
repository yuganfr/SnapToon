"""
SnapToon — Application Configuration
All tuneable constants live here. Import from modules; do not scatter magic numbers.
"""

# ── Camera ────────────────────────────────────────────────────────────────────
CAMERA_INDEX: int = 0
FRAME_WIDTH: int = 640
FRAME_HEIGHT: int = 480
CAMERA_RETRY_ATTEMPTS: int = 3

# ── Region Selection ──────────────────────────────────────────────────────────
# Minimum area (pixels²) for a selection to be considered valid
MIN_REGION_AREA: int = 400          # 20×20 pixels minimum

# ── Snap Gesture Detector ─────────────────────────────────────────────────────
# Distance between thumb-tip and middle-finger-tip that arms the detector.
# Expressed in normalised coordinates (0–1 of frame width/height).
SNAP_PROXIMITY_THRESHOLD: float = 0.12

# Minimum distance the fingers must separate after contact to count as a snap.
SNAP_MIN_MOVEMENT: float = 0.045

# Maximum elapsed time (seconds) between arm and fire for the gesture to be valid.
SNAP_GESTURE_WINDOW: float = 0.5

# Minimum pause (seconds) before the detector can fire again.
SNAP_COOLDOWN: float = 1.0

# MediaPipe minimum detection / tracking confidence for hand landmarks.
SNAP_MIN_DETECTION_CONFIDENCE: float = 0.7
SNAP_MIN_TRACKING_CONFIDENCE: float = 0.5

# ── Cartoon Engine ─────────────────────────────────────────────────────────────
# Bilateral filter — higher sigma values → stronger smoothing but slower.
BILATERAL_D: int = 9                # Diameter of each pixel neighbourhood
BILATERAL_SIGMA_COLOR: float = 75.0
BILATERAL_SIGMA_SPACE: float = 75.0
BILATERAL_ITERATIONS: int = 2       # Number of successive bilateral passes

# Median blur kernel for edge pre-processing (must be odd).
MEDIAN_KERNEL: int = 7

# Adaptive threshold for edge mask.
ADAPTIVE_BLOCK_SIZE: int = 9        # Neighbourhood size (odd, > 1)
ADAPTIVE_C: int = 2                 # Constant subtracted from mean

# ── Display / UI ──────────────────────────────────────────────────────────────
WINDOW_NAME: str = "SnapToon"

# Rectangle colours (BGR)
RECT_COLOR_IDLE: tuple = (0, 200, 255)       # Amber — selection visible, no effect
RECT_COLOR_ACTIVE: tuple = (0, 255, 60)      # Green — cartoon mode active
RECT_COLOR_SELECTING: tuple = (255, 200, 0)  # Blue — currently dragging

# Overlay text
FONT_SCALE: float = 0.55
FONT_THICKNESS: int = 1
STATUS_BAR_HEIGHT: int = 24
TEXT_COLOR: tuple = (255, 255, 255)
TEXT_BG_COLOR: tuple = (0, 0, 0)

# Landmark dot colour in debug mode
LANDMARK_COLOR: tuple = (0, 255, 180)
LANDMARK_RADIUS: int = 4

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE: str = "logs/snaptoon.log"
LOG_LEVEL: str = "INFO"

# ── V3: Optical Flow Tracking ─────────────────────────────────────────────────
OF_MAX_CORNERS: int = 100
OF_QUALITY_LEVEL: float = 0.3
OF_MIN_DISTANCE: float = 7.0
OF_BLOCK_SIZE: int = 7
OF_WIN_SIZE: tuple = (15, 15)
OF_MAX_LEVEL: int = 2
OF_MIN_CONFIDENCE: float = 0.3
OF_MIN_FEATURES: int = 5
TRACKING_ENABLED_DEFAULT: bool = False   # tracking off by default; T key to toggle

# ── V2: Gesture Selection ─────────────────────────────────────────────────────
PINCH_PROXIMITY_THRESHOLD: float = 0.08   # thumb-index distance to start pinch
PINCH_RELEASE_THRESHOLD: float = 0.11     # distance at which pinch is released
PINCH_CONFIRMATION_FRAMES: int = 3        # consecutive frames needed to confirm pinch
PINCH_COOLDOWN: float = 0.8               # seconds between pinch selection events
TRACKING_GRACE_FRAMES: int = 3            # missed frames before returning None
LANDMARK_SMOOTH_ALPHA: float = 0.4        # EMA alpha (0=no update, 1=no smoothing)
GESTURE_SNAP_SEPARATION: float = 0.05     # min separation between pinch and snap zones

# ── AI Style Engine ───────────────────────────────────────────────────────────
# Path to ONNX models directory (relative to project root)
MODELS_DIR: str = "assets/models"
ANIME_MODEL_FILENAME: str = "animegan_face_paint.onnx"
ANIME_INPUT_SIZE: int = 512               # AnimeGAN native resolution
# Oil painting brush radius — reduce if ROI is very small
OIL_PAINTING_SIZE: int = 7
