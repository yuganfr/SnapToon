"""
tests/test_effect_presets.py

Tests for effect_presets module: preset lookup, fallback, and image transforms.
"""

import numpy as np
import pytest

from modules.effect_presets import (
    PRESETS,
    PRESET_NAMES,
    get_preset,
    apply_preset,
)
from modules.cartoon_engine import CartoonConfig


# ── Helpers ───────────────────────────────────────────────────────────────────

def _test_image(h: int = 100, w: int = 150, seed: int = 42) -> np.ndarray:
    """Generate a reproducible BGR test image with varied content."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (h, w, 3), dtype=np.uint8)


# ── PRESETS dictionary ────────────────────────────────────────────────────────

class TestPresetsDict:
    def test_all_four_names_present(self):
        for name in PRESET_NAMES:
            assert name in PRESETS, f"Missing preset: {name}"

    def test_all_values_are_cartoon_config(self):
        for name, cfg in PRESETS.items():
            assert isinstance(cfg, CartoonConfig), f"{name} is not a CartoonConfig"

    def test_preset_names_list_matches_dict(self):
        assert set(PRESET_NAMES) == set(PRESETS.keys())


# ── get_preset ────────────────────────────────────────────────────────────────

class TestGetPreset:
    @pytest.mark.parametrize("name", PRESET_NAMES)
    def test_known_name_returns_config(self, name):
        cfg = get_preset(name)
        assert isinstance(cfg, CartoonConfig)

    def test_unknown_name_returns_classic(self):
        cfg = get_preset("does_not_exist")
        classic = get_preset("classic")
        # Must equal the classic config
        assert cfg == classic

    def test_empty_string_falls_back_to_classic(self):
        cfg = get_preset("")
        assert cfg == get_preset("classic")

    def test_case_sensitive(self):
        """Preset names are case-sensitive; "Classic" is not "classic"."""
        cfg = get_preset("Classic")
        assert cfg == get_preset("classic")  # falls back

    def test_classic_preset_values(self):
        cfg = get_preset("classic")
        assert cfg.bilateral_d == 9
        assert cfg.bilateral_sigma_color == 75.0
        assert cfg.bilateral_sigma_space == 75.0
        assert cfg.bilateral_iterations == 2
        assert cfg.median_kernel == 7
        assert cfg.adaptive_block_size == 9
        assert cfg.adaptive_c == 2

    def test_strong_edge_preset_values(self):
        cfg = get_preset("strong_edge")
        assert cfg.median_kernel == 5
        assert cfg.adaptive_block_size == 7
        assert cfg.adaptive_c == 1

    def test_smooth_illustration_preset_values(self):
        cfg = get_preset("smooth_illustration")
        assert cfg.bilateral_d == 15
        assert cfg.bilateral_sigma_color == 120.0
        assert cfg.bilateral_iterations == 3
        assert cfg.adaptive_c == 4

    def test_high_detail_preset_values(self):
        cfg = get_preset("high_detail")
        assert cfg.bilateral_d == 5
        assert cfg.bilateral_sigma_color == 50.0
        assert cfg.bilateral_iterations == 1
        assert cfg.median_kernel == 3


# ── apply_preset ──────────────────────────────────────────────────────────────

class TestApplyPreset:
    @pytest.mark.parametrize("name", PRESET_NAMES)
    def test_output_shape_equals_input(self, name):
        img = _test_image()
        result = apply_preset(img, name)
        assert result.shape == img.shape

    @pytest.mark.parametrize("name", PRESET_NAMES)
    def test_output_dtype_uint8(self, name):
        img = _test_image()
        result = apply_preset(img, name)
        assert result.dtype == np.uint8

    def test_does_not_mutate_input(self):
        img = _test_image()
        original = img.copy()
        apply_preset(img, "classic")
        np.testing.assert_array_equal(img, original)

    def test_unknown_preset_does_not_raise(self):
        img = _test_image()
        result = apply_preset(img, "nonexistent_preset")
        assert result.shape == img.shape

    def test_different_presets_produce_different_outputs(self):
        """Each preset should produce a distinct result on a suitable image."""
        img = _test_image(h=120, w=160, seed=0)
        outputs = {name: apply_preset(img, name) for name in PRESET_NAMES}
        for i, name_a in enumerate(PRESET_NAMES):
            for name_b in PRESET_NAMES[i + 1:]:
                # They should not be pixel-for-pixel identical
                are_equal = np.array_equal(outputs[name_a], outputs[name_b])
                assert not are_equal, (
                    f"Presets '{name_a}' and '{name_b}' produced identical output"
                )

    def test_result_differs_from_input(self):
        """Transformation should change the image, not pass it through unchanged."""
        img = _test_image(h=100, w=150, seed=5)
        result = apply_preset(img, "classic")
        assert not np.array_equal(result, img)
