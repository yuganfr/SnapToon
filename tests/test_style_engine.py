"""
tests/test_style_engine.py

Tests for StyleEngine and the extended effect_presets dispatcher.
All tests run without a camera or GPU.
The anime (ONNX) tests are skipped when the model file is absent so the
suite stays green in environments that only have the OpenCV styles.
"""

import os

import numpy as np
import pytest

from modules.style_engine import StyleEngine, StyleConfig, StyleName, STYLE_NAMES, STYLE_LABELS
from modules.effect_presets import apply_preset, ALL_EFFECT_NAMES, PRESET_NAMES


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def engine() -> StyleEngine:
    return StyleEngine()


@pytest.fixture()
def colour_image() -> np.ndarray:
    """100×150 BGR image — large enough for all style functions."""
    img = np.zeros((100, 150, 3), dtype=np.uint8)
    img[:50, :75]  = (200, 50,  30)
    img[:50, 75:]  = (30,  200, 50)
    img[50:, :75]  = (50,  30,  200)
    img[50:, 75:]  = (180, 180, 20)
    # Add some texture so oil painting / pencil have features to work with
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 30, img.shape, dtype=np.uint8)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


_ANIME_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets", "models", "animegan_face_paint.onnx",
)
_ANIME_AVAILABLE = os.path.isfile(_ANIME_MODEL_PATH)


# ── Style names list ──────────────────────────────────────────────────────────

class TestStyleNames:
    def test_style_names_is_list_of_strings(self):
        assert isinstance(STYLE_NAMES, list)
        assert all(isinstance(n, str) for n in STYLE_NAMES)

    def test_all_enum_values_in_style_names(self):
        for member in StyleName:
            assert member.value in STYLE_NAMES

    def test_style_labels_covers_all_names(self):
        for name in STYLE_NAMES:
            assert name in STYLE_LABELS, f"Missing label for {name!r}"

    def test_all_effect_names_contains_cartoon_presets(self):
        for p in PRESET_NAMES:
            assert p in ALL_EFFECT_NAMES

    def test_all_effect_names_contains_style_names(self):
        for s in STYLE_NAMES:
            assert s in ALL_EFFECT_NAMES


# ── Output contract (shape, dtype, no mutation) ───────────────────────────────

class TestOutputContract:
    @pytest.mark.parametrize("style", [
        "pencil_sketch", "colour_sketch", "watercolour",
        "oil_painting", "detail_enhance", "edge_preserve",
    ])
    def test_output_shape_matches_input(self, engine, colour_image, style):
        result = engine.transform(colour_image, style)
        assert result.shape == colour_image.shape, (
            f"Style {style!r}: expected {colour_image.shape}, got {result.shape}"
        )

    @pytest.mark.parametrize("style", [
        "pencil_sketch", "colour_sketch", "watercolour",
        "oil_painting", "detail_enhance", "edge_preserve",
    ])
    def test_output_is_uint8(self, engine, colour_image, style):
        result = engine.transform(colour_image, style)
        assert result.dtype == np.uint8, f"Style {style!r}: expected uint8"

    @pytest.mark.parametrize("style", [
        "pencil_sketch", "colour_sketch", "watercolour",
        "oil_painting", "detail_enhance", "edge_preserve",
    ])
    def test_input_not_mutated(self, engine, colour_image, style):
        original = colour_image.copy()
        engine.transform(colour_image, style)
        np.testing.assert_array_equal(colour_image, original,
            err_msg=f"Style {style!r} mutated the input")

    @pytest.mark.parametrize("style", [
        "pencil_sketch", "colour_sketch", "watercolour",
        "oil_painting", "detail_enhance", "edge_preserve",
    ])
    def test_result_differs_from_input(self, engine, colour_image, style):
        result = engine.transform(colour_image, style)
        assert not np.array_equal(result, colour_image), (
            f"Style {style!r} produced identical output — no transformation occurred"
        )

    def test_output_is_new_object(self, engine, colour_image):
        result = engine.transform(colour_image, "watercolour")
        assert result is not colour_image


# ── Edge cases ────────────────────────────────────────────────────────────────

class TestEdgeCases:
    def test_none_input_returns_safe_array(self, engine):
        result = engine.transform(None, "watercolour")
        assert result is not None
        assert isinstance(result, np.ndarray)

    def test_empty_image_returns_safe_array(self, engine):
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        result = engine.transform(empty, "watercolour")
        assert result is not None

    def test_tiny_image_oil_painting_fallback(self, engine):
        """Image smaller than 2*oil_size should not crash."""
        tiny = np.random.randint(0, 255, (10, 10, 3), dtype=np.uint8)
        result = engine.transform(tiny, "oil_painting")
        assert result.shape == (10, 10, 3)

    def test_unknown_style_falls_back(self, engine, colour_image):
        result = engine.transform(colour_image, "nonexistent_style_xyz")
        assert result.shape == colour_image.shape
        assert result.dtype == np.uint8

    def test_wrong_channels_returns_copy(self, engine):
        gray = np.zeros((64, 64), dtype=np.uint8)
        result = engine.transform(gray, "watercolour")
        assert result is not None


# ── Anime / ONNX tests (skipped if model absent) ──────────────────────────────

@pytest.mark.skipif(not _ANIME_AVAILABLE, reason="AnimeGAN ONNX model not present in assets/models/")
class TestAnimeStyle:
    def test_anime_output_shape(self, engine, colour_image):
        result = engine.transform(colour_image, "anime")
        assert result.shape == colour_image.shape

    def test_anime_output_uint8(self, engine, colour_image):
        result = engine.transform(colour_image, "anime")
        assert result.dtype == np.uint8

    def test_anime_does_not_mutate_input(self, engine, colour_image):
        original = colour_image.copy()
        engine.transform(colour_image, "anime")
        np.testing.assert_array_equal(colour_image, original)

    def test_anime_output_values_in_range(self, engine, colour_image):
        result = engine.transform(colour_image, "anime")
        assert result.min() >= 0
        assert result.max() <= 255

    def test_anime_is_neural_available(self, engine):
        assert engine.is_neural_available()

    def test_preload_neural_returns_true(self, engine):
        assert engine.preload_neural()


# ── effect_presets.apply_preset integration ───────────────────────────────────

class TestApplyPresetDispatch:
    @pytest.mark.parametrize("style", [
        "pencil_sketch", "colour_sketch", "watercolour",
        "oil_painting", "detail_enhance", "edge_preserve",
    ])
    def test_apply_preset_routes_to_style_engine(self, colour_image, style):
        result = apply_preset(colour_image, style)
        assert result.shape == colour_image.shape
        assert result.dtype == np.uint8

    def test_apply_preset_cartoon_still_works(self, colour_image):
        result = apply_preset(colour_image, "classic")
        assert result.shape == colour_image.shape

    def test_apply_preset_unknown_falls_back(self, colour_image):
        result = apply_preset(colour_image, "definitely_not_a_preset")
        assert result.shape == colour_image.shape

    @pytest.mark.skipif(not _ANIME_AVAILABLE, reason="AnimeGAN model absent")
    def test_apply_preset_anime_dispatches(self, colour_image):
        result = apply_preset(colour_image, "anime")
        assert result.shape == colour_image.shape


# ── ALL_EFFECT_NAMES cycling ──────────────────────────────────────────────────

class TestAllEffectNames:
    def test_length_is_cartoon_plus_styles(self):
        assert len(ALL_EFFECT_NAMES) == len(PRESET_NAMES) + len(STYLE_NAMES)

    def test_no_duplicates(self):
        assert len(ALL_EFFECT_NAMES) == len(set(ALL_EFFECT_NAMES))

    def test_cartoon_presets_come_first(self):
        for i, p in enumerate(PRESET_NAMES):
            assert ALL_EFFECT_NAMES[i] == p
