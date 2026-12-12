"""
modules/effect_presets.py — Named cartoon effect configurations for SnapToon V4+.

Four OpenCV cartoon presets plus six AI/artistic style names.

Preset dispatch order:
  1. If name is in PRESETS dict → CartoonEngine transform
  2. If name is in STYLE_NAMES  → StyleEngine transform
  3. Unknown                    → "classic" cartoon fallback

The full ordered list for E-key cycling is ALL_EFFECT_NAMES.
"""

import logging
from typing import Final

import numpy as np

from modules.cartoon_engine import CartoonConfig, CartoonEngine

logger = logging.getLogger(__name__)


# ── Preset definitions ────────────────────────────────────────────────────────

PRESETS: Final[dict[str, CartoonConfig]] = {
    "classic": CartoonConfig(
        bilateral_d=9,
        bilateral_sigma_color=75.0,
        bilateral_sigma_space=75.0,
        bilateral_iterations=2,
        median_kernel=7,
        adaptive_block_size=9,
        adaptive_c=2,
    ),
    "strong_edge": CartoonConfig(
        bilateral_d=9,
        bilateral_sigma_color=75.0,
        bilateral_sigma_space=75.0,
        bilateral_iterations=2,
        median_kernel=5,
        adaptive_block_size=7,
        adaptive_c=1,
    ),
    "smooth_illustration": CartoonConfig(
        bilateral_d=15,
        bilateral_sigma_color=120.0,
        bilateral_sigma_space=120.0,
        bilateral_iterations=3,
        median_kernel=7,
        adaptive_block_size=9,
        adaptive_c=4,
    ),
    "high_detail": CartoonConfig(
        bilateral_d=5,
        bilateral_sigma_color=50.0,
        bilateral_sigma_space=50.0,
        bilateral_iterations=1,
        median_kernel=3,
        adaptive_block_size=7,
        adaptive_c=2,
    ),
}

PRESET_NAMES: Final[list[str]] = ["classic", "strong_edge", "smooth_illustration", "high_detail"]


# ── AI / artistic style names (dispatched via StyleEngine) ───────────────────
# Import here to avoid circular imports at module level
from modules.style_engine import STYLE_NAMES  # noqa: E402

# Full ordered list used by the E-key cycle in main.py
ALL_EFFECT_NAMES: list[str] = PRESET_NAMES + STYLE_NAMES


# ── Public API ────────────────────────────────────────────────────────────────

def get_preset(name: str) -> CartoonConfig:
    """
    Return the CartoonConfig for *name*.

    Falls back to "classic" if *name* is not recognised.
    """
    if name not in PRESETS:
        logger.warning("effect_presets: unknown preset %r — falling back to 'classic'", name)
        return PRESETS["classic"]
    return PRESETS[name]


def apply_preset(image: np.ndarray, preset_name: str) -> np.ndarray:
    """
    Convenience function: apply a named effect to *image*.

    Dispatches to CartoonEngine for cartoon preset names, or StyleEngine for
    AI/artistic style names.  Falls back to "classic" cartoon for unknowns.

    Parameters
    ----------
    image : np.ndarray
        A BGR image (H × W × 3, uint8).
    preset_name : str
        Any name in ALL_EFFECT_NAMES; falls back to "classic" if not found.

    Returns
    -------
    np.ndarray
        Styled image with identical shape and dtype.
    """
    if preset_name in PRESETS:
        config = PRESETS[preset_name]
        engine = CartoonEngine(config)
        return engine.transform(image)

    if preset_name in STYLE_NAMES:
        # Lazy import to keep startup fast when only cartoon presets are used
        from modules.style_engine import StyleEngine
        _engine = StyleEngine()
        return _engine.transform(image, preset_name)

    logger.warning(
        "effect_presets.apply_preset: unknown preset %r — falling back to 'classic'",
        preset_name,
    )
    return CartoonEngine(PRESETS["classic"]).transform(image)
