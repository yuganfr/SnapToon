"""
tests/test_cartoon_engine.py

Tests for CartoonEngine.
All tests run without a camera; they use synthetic BGR images.
"""

import numpy as np
import pytest

from modules.cartoon_engine import CartoonEngine, CartoonConfig


@pytest.fixture()
def engine() -> CartoonEngine:
    return CartoonEngine()


@pytest.fixture()
def colour_image() -> np.ndarray:
    """100×150 BGR image with varied colours — good for bilateral filter testing."""
    img = np.zeros((100, 150, 3), dtype=np.uint8)
    img[:50, :75] = (200, 50, 30)
    img[:50, 75:] = (30, 200, 50)
    img[50:, :75] = (50, 30, 200)
    img[50:, 75:] = (180, 180, 20)
    return img


class TestOutputShape:
    def test_same_height(self, engine, colour_image):
        result = engine.transform(colour_image)
        assert result.shape[0] == colour_image.shape[0]

    def test_same_width(self, engine, colour_image):
        result = engine.transform(colour_image)
        assert result.shape[1] == colour_image.shape[1]

    def test_three_channels(self, engine, colour_image):
        result = engine.transform(colour_image)
        assert result.ndim == 3
        assert result.shape[2] == 3

    def test_uint8_dtype(self, engine, colour_image):
        result = engine.transform(colour_image)
        assert result.dtype == np.uint8


class TestNoMutation:
    def test_input_unchanged(self, engine, colour_image):
        original = colour_image.copy()
        engine.transform(colour_image)
        np.testing.assert_array_equal(colour_image, original)

    def test_returns_distinct_array(self, engine, colour_image):
        result = engine.transform(colour_image)
        # Result should not be the same object as input
        assert result is not colour_image


class TestVisualDifference:
    def test_cartoon_differs_from_input(self, engine, colour_image):
        """The transformation should produce a visually different image."""
        result = engine.transform(colour_image)
        # At least some pixels should differ
        assert not np.array_equal(result, colour_image)


class TestEdgeCases:
    def test_empty_image_returns_safe_output(self, engine):
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        # Should not raise
        result = engine.transform(empty)
        assert result is not None

    def test_none_input(self, engine):
        # Should not raise; must return something
        result = engine.transform(None)
        assert result is not None

    def test_single_pixel(self, engine):
        img = np.array([[[100, 150, 200]]], dtype=np.uint8)
        result = engine.transform(img)
        assert result.shape == (1, 1, 3)

    def test_small_image(self, engine):
        """20×20 image — smaller than typical block sizes."""
        img = np.random.randint(0, 256, (20, 20, 3), dtype=np.uint8)
        result = engine.transform(img)
        assert result.shape == (20, 20, 3)

    def test_large_image_shape(self, engine):
        img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        result = engine.transform(img)
        assert result.shape == (480, 640, 3)


class TestConfigurability:
    def test_custom_config(self):
        cfg = CartoonConfig(bilateral_d=5, bilateral_iterations=1)
        eng = CartoonEngine(cfg)
        img = np.random.randint(0, 256, (60, 80, 3), dtype=np.uint8)
        result = eng.transform(img)
        assert result.shape == (60, 80, 3)
