"""
modules/cartoon_engine.py — Cartoon-style image transformation pipeline.

CartoonEngine applies a bilateral + edge-overlay effect to any BGR image region.
It never modifies the input array in-place and always returns an array of the
same shape and dtype as the input.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from config.settings import (
    BILATERAL_D,
    BILATERAL_SIGMA_COLOR,
    BILATERAL_SIGMA_SPACE,
    BILATERAL_ITERATIONS,
    MEDIAN_KERNEL,
    ADAPTIVE_BLOCK_SIZE,
    ADAPTIVE_C,
)

logger = logging.getLogger(__name__)


@dataclass
class CartoonConfig:
    bilateral_d: int = BILATERAL_D
    bilateral_sigma_color: float = BILATERAL_SIGMA_COLOR
    bilateral_sigma_space: float = BILATERAL_SIGMA_SPACE
    bilateral_iterations: int = BILATERAL_ITERATIONS
    median_kernel: int = MEDIAN_KERNEL
    adaptive_block_size: int = ADAPTIVE_BLOCK_SIZE
    adaptive_c: int = ADAPTIVE_C


class CartoonEngine:
    """
    Transforms a BGR image into a cartoon-style representation.

    Pipeline:
      1. Bilateral filter (×N iterations) — smooth colour, preserve edges.
      2. Convert to grayscale.
      3. Median blur — reduce noise before edge detection.
      4. Adaptive threshold — produce a binary edge mask.
      5. Bitwise-AND the colour image with the edge mask.
    """

    def __init__(self, config: Optional[CartoonConfig] = None) -> None:
        self._cfg = config or CartoonConfig()

    # ── Public API ────────────────────────────────────────────────────────────

    def transform(self, image: np.ndarray) -> np.ndarray:
        """
        Apply cartoon transformation.

        Parameters
        ----------
        image : np.ndarray
            A BGR image (H × W × 3, uint8).

        Returns
        -------
        np.ndarray
            Cartoon-style BGR image with identical shape and dtype.
            Returns a copy of the input if the image is empty or invalid.
        """
        if image is None or image.size == 0:
            logger.warning("CartoonEngine.transform received an empty image")
            return image.copy() if image is not None else np.zeros((1, 1, 3), dtype=np.uint8)

        if image.ndim != 3 or image.shape[2] != 3:
            logger.warning(
                "CartoonEngine.transform expected HxWx3 image, got shape %s", image.shape
            )
            return image.copy()

        try:
            return self._pipeline(image)
        except Exception:
            logger.exception("Cartoon transformation failed; returning original")
            return image.copy()

    # ── Pipeline ──────────────────────────────────────────────────────────────

    def _pipeline(self, image: np.ndarray) -> np.ndarray:
        # Step 1 — Bilateral filtering (colour smoothing)
        smooth = image.copy()
        for _ in range(self._cfg.bilateral_iterations):
            smooth = cv2.bilateralFilter(
                smooth,
                self._cfg.bilateral_d,
                self._cfg.bilateral_sigma_color,
                self._cfg.bilateral_sigma_space,
            )

        # Step 2 — Grayscale for edge detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Step 3 — Median blur to reduce noise
        blurred = cv2.medianBlur(gray, self._cfg.median_kernel)

        # Step 4 — Adaptive threshold → edge mask
        edges = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            self._cfg.adaptive_block_size,
            self._cfg.adaptive_c,
        )

        # Step 5 — Combine colour with edges
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        cartoon = cv2.bitwise_and(smooth, edges_bgr)

        return cartoon
