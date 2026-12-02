"""Characterize the user's pre-existing RGBA/grayscale fix before publication."""
import unittest

import numpy as np

from src.utils import binarize_image


class ExistingNormalizationTests(unittest.TestCase):
    def test_rgba_input_keeps_the_expected_black_text_mask(self):
        image = np.full((2, 2, 4), 255, dtype=np.uint8)
        image[0, 0, :3] = 0
        np.testing.assert_array_equal(binarize_image(image), [[False, True], [True, True]])

    def test_grayscale_input_keeps_the_expected_black_text_mask(self):
        image = np.array([[0, 255], [255, 255]], dtype=np.uint8)
        np.testing.assert_array_equal(binarize_image(image), [[False, True], [True, True]])
