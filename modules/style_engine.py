"""
modules/style_engine.py — AI-style and OpenCV artistic effect transformations.

Provides two layers of effects that plug into the same interface as CartoonEngine:

  1. OpenCV artistic effects (zero extra dependencies, real-time):
       - pencil_sketch   — greyscale pencil drawing
       - colour_sketch   — colour pencil drawing
       - watercolour     — cv2.stylization paint-like effect
       - oil_painting    — cv2.xphoto.oilPainting chunky brushstroke
       - detail_enhance  — HDR pop-art sharpening
       - edge_preserve   — edge-preserving smooth illustration

  2. Neural style (ONNX via cv2.dnn, ~8 MB model, loaded once):
       - anime           — AnimeGANv2 face-paint style
         Input:  any-size BGR ROI  → resize to 512×512 → NCHW float32
         Output: resize back to original dimensions

All transforms:
  - accept a BGR uint8 ndarray of any size
  - return a BGR uint8 ndarray of the same size
  - never mutate the input
  - are safe to call on small ROIs
"""

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── Style names ───────────────────────────────────────────────────────────────

class StyleName(str, Enum):
    # OpenCV artistic
    PENCIL_SKETCH    = "pencil_sketch"
    COLOUR_SKETCH    = "colour_sketch"
    WATERCOLOUR      = "watercolour"
    OIL_PAINTING     = "oil_painting"
    DETAIL_ENHANCE   = "detail_enhance"
    EDGE_PRESERVE    = "edge_preserve"
    # Neural / AI
    ANIME            = "anime"

STYLE_NAMES: list[str] = [s.value for s in StyleName]

# Human-readable labels for the UI overlay
STYLE_LABELS: dict[str, str] = {
    "pencil_sketch":  "Pencil Sketch",
    "colour_sketch":  "Colour Sketch",
    "watercolour":    "Watercolour",
    "oil_painting":   "Oil Painting",
    "detail_enhance": "Detail Enhance",
    "edge_preserve":  "Edge Preserve",
    "anime":          "Anime (AI)",
}

# ── ONNX model paths ──────────────────────────────────────────────────────────

_DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets", "models",
)
_ANIME_MODEL_FILENAME = "animegan_face_paint.onnx"


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class StyleConfig:
    # OpenCV artistic parameters
    pencil_sigma_s:        float = 60.0
    pencil_sigma_r:        float = 0.07
    pencil_shade_factor:   float = 0.05
    watercolour_sigma_s:   float = 60.0
    watercolour_sigma_r:   float = 0.45
    oil_size:              int   = 7
    oil_dyn_ratio:         int   = 1
    detail_sigma_s:        float = 10.0
    detail_sigma_r:        float = 0.15
    edge_sigma_s:          float = 60.0
    edge_sigma_r:          float = 0.4
    # Neural model
    model_dir:             str   = _DEFAULT_MODEL_DIR
    anime_input_size:      int   = 512     # AnimeGAN native resolution


# ── Main engine ───────────────────────────────────────────────────────────────

class StyleEngine:
    """
    Applies a named artistic or AI style to a BGR image region.

    Usage::

        engine = StyleEngine()
        result = engine.transform(roi, "anime")
        result = engine.transform(roi, "watercolour")
    """

    def __init__(self, config: Optional[StyleConfig] = None) -> None:
        self._cfg = config or StyleConfig()
        self._anime_net: Optional[cv2.dnn.Net] = None
        self._anime_net_loaded: bool = False   # True once a load attempt has been made

    # ── Public API ────────────────────────────────────────────────────────────

    def transform(self, image: np.ndarray, style: str) -> np.ndarray:
        """
        Apply *style* to *image*.

        Parameters
        ----------
        image : np.ndarray
            BGR uint8 image of any size (H×W×3).
        style : str
            One of STYLE_NAMES.  Falls back to 'watercolour' if unknown.

        Returns
        -------
        np.ndarray
            Styled BGR uint8 image with the same H×W.
        """
        if image is None or image.size == 0:
            logger.warning("StyleEngine.transform: empty image")
            return _safe_copy(image)

        if image.ndim != 3 or image.shape[2] != 3:
            logger.warning("StyleEngine.transform: expected H×W×3 BGR, got %s", image.shape)
            return _safe_copy(image)

        try:
            return self._dispatch(image, style)
        except Exception:
            logger.exception("StyleEngine.transform failed for style=%r; returning original", style)
            return image.copy()

    def is_neural_available(self) -> bool:
        """True if the anime ONNX model file exists on disk."""
        return os.path.isfile(self._anime_model_path())

    def preload_neural(self) -> bool:
        """
        Load the ONNX model eagerly (optional).
        Returns True on success, False on failure.
        """
        return self._get_anime_net() is not None

    # ── Dispatch ──────────────────────────────────────────────────────────────

    def _dispatch(self, image: np.ndarray, style: str) -> np.ndarray:
        s = style.lower().strip()
        if s == StyleName.PENCIL_SKETCH:
            return self._pencil_sketch(image, colour=False)
        if s == StyleName.COLOUR_SKETCH:
            return self._pencil_sketch(image, colour=True)
        if s == StyleName.WATERCOLOUR:
            return self._watercolour(image)
        if s == StyleName.OIL_PAINTING:
            return self._oil_painting(image)
        if s == StyleName.DETAIL_ENHANCE:
            return self._detail_enhance(image)
        if s == StyleName.EDGE_PRESERVE:
            return self._edge_preserve(image)
        if s == StyleName.ANIME:
            return self._anime(image)
        logger.warning("StyleEngine: unknown style %r — using watercolour", style)
        return self._watercolour(image)

    # ── OpenCV artistic effects ───────────────────────────────────────────────

    def _pencil_sketch(self, image: np.ndarray, colour: bool) -> np.ndarray:
        c = self._cfg
        _, col = cv2.pencilSketch(
            image,
            sigma_s=c.pencil_sigma_s,
            sigma_r=c.pencil_sigma_r,
            shade_factor=c.pencil_shade_factor,
        )
        if colour:
            return col
        # Return greyscale as 3-channel BGR
        gray_3ch = cv2.cvtColor(
            cv2.cvtColor(col, cv2.COLOR_BGR2GRAY),
            cv2.COLOR_GRAY2BGR,
        )
        return gray_3ch

    def _watercolour(self, image: np.ndarray) -> np.ndarray:
        c = self._cfg
        return cv2.stylization(image, sigma_s=c.watercolour_sigma_s, sigma_r=c.watercolour_sigma_r)

    def _oil_painting(self, image: np.ndarray) -> np.ndarray:
        c = self._cfg
        # oilPainting needs size >= 1 and image dimension > 2*size
        h, w = image.shape[:2]
        size = c.oil_size
        if h <= 2 * size or w <= 2 * size:
            # ROI too small — fall back to watercolour
            return self._watercolour(image)
        return cv2.xphoto.oilPainting(image, size, c.oil_dyn_ratio)

    def _detail_enhance(self, image: np.ndarray) -> np.ndarray:
        c = self._cfg
        return cv2.detailEnhance(image, sigma_s=c.detail_sigma_s, sigma_r=c.detail_sigma_r)

    def _edge_preserve(self, image: np.ndarray) -> np.ndarray:
        c = self._cfg
        return cv2.edgePreservingFilter(
            image, flags=1, sigma_s=c.edge_sigma_s, sigma_r=c.edge_sigma_r
        )

    # ── Neural / AI style ─────────────────────────────────────────────────────

    def _anime(self, image: np.ndarray) -> np.ndarray:
        net = self._get_anime_net()
        if net is None:
            logger.warning(
                "Anime model not available at %s — falling back to watercolour",
                self._anime_model_path(),
            )
            return self._watercolour(image)

        h, w = image.shape[:2]
        size = self._cfg.anime_input_size

        # Resize to model's native input size
        resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)

        # Build NCHW blob: float32, mean-subtracted to [-1, 1], BGR→RGB
        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0 / 127.5,
            size=(size, size),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
            crop=False,
        )

        net.setInput(blob)
        output = net.forward()   # shape (1, 3, size, size), float32, range ~ [-1, 1]

        # Convert NCHW float32 → HWC uint8 BGR
        # output[0] is (3, H, W) in RGB order
        out_hwc_rgb = output[0].transpose(1, 2, 0)                   # (H, W, 3) RGB
        out_hwc_bgr = cv2.cvtColor(out_hwc_rgb, cv2.COLOR_RGB2BGR)   # (H, W, 3) BGR
        out_uint8   = np.clip((out_hwc_bgr + 1.0) * 127.5, 0, 255).astype(np.uint8)

        # Resize back to original ROI dimensions
        if (h, w) != (size, size):
            out_uint8 = cv2.resize(out_uint8, (w, h), interpolation=cv2.INTER_LINEAR)

        return out_uint8

    # ── Model management ──────────────────────────────────────────────────────

    def _get_anime_net(self) -> Optional[cv2.dnn.Net]:
        """Load and cache the ONNX model.  Returns None if unavailable."""
        if self._anime_net is not None:
            return self._anime_net
        if self._anime_net_loaded:
            # Already attempted and failed
            return None

        self._anime_net_loaded = True
        path = self._anime_model_path()
        if not os.path.isfile(path):
            logger.warning(
                "Anime ONNX model not found at: %s\n"
                "Download it from:\n"
                "  https://huggingface.co/akhaliq/AnimeGANv2-ONNX/resolve/main/"
                "face_paint_512_v2_0.onnx\n"
                "and save it as: %s",
                path, path,
            )
            return None

        try:
            net = cv2.dnn.readNetFromONNX(path)
            # Stay on CPU — do not force CUDA
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self._anime_net = net
            logger.info("AnimeGAN ONNX model loaded from: %s", path)
            return net
        except Exception:
            logger.exception("Failed to load ONNX model from: %s", path)
            return None

    def _anime_model_path(self) -> str:
        return os.path.join(self._cfg.model_dir, _ANIME_MODEL_FILENAME)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_copy(image: Optional[np.ndarray]) -> np.ndarray:
    if image is None:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    return image.copy()
