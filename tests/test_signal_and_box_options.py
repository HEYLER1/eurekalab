import unittest
from unittest.mock import patch

import numpy as np

from scripts.diagnose_errors import classify_page
from src.box_refinement import merge_line_fragments, nested_mask, suppress_nested
from src.lf_utils import get_tesseract_labels, page_background


class BoxRefinementTests(unittest.TestCase):
    def test_suppress_nested_drops_inner_boxes_and_keeps_outer_and_disjoint(self):
        boxes = [(10, 10, 100, 40), (20, 15, 20, 20), (150, 10, 50, 40)]
        self.assertEqual(suppress_nested(boxes, containment=0.7),
                         [(10, 10, 100, 40), (150, 10, 50, 40)])

    def test_nested_mask_handles_exact_duplicate_by_keeping_first(self):
        boxes = [(10, 10, 40, 20), (10, 10, 40, 20)]
        self.assertEqual(nested_mask(boxes, containment=0.7).tolist(), [False, True])

    def test_merge_line_fragments_joins_close_same_line_boxes_only(self):
        boxes = [(10, 20, 30, 20), (44, 21, 26, 19), (10, 80, 30, 20)]
        self.assertEqual(merge_line_fragments(boxes, gap=0.3),
                         [(10, 20, 60, 20), (10, 80, 30, 20)])


class SignalOptionTests(unittest.TestCase):
    def test_sauvola_detects_dim_stroke_on_shaded_background(self):
        # Smooth illumination gradient where global Otsu misclassifies dark shading,
        # while local Sauvola separates local ink from local background.
        gradient = np.linspace(80, 240, 200, dtype=np.float64)[None, :].repeat(80, axis=0)
        gradient[30:50, 20:35] = 30  # dark stroke inside the shaded side
        image = gradient.astype(np.uint8)
        bg = page_background(image, binarization='sauvola', window=31, k=0.2)
        self.assertEqual(bg.dtype, np.bool_)
        self.assertFalse(bg[40, 27])  # stroke is foreground (False)
        self.assertTrue(bg[10, 180])  # bright background is True

    def test_unknown_binarization_raises(self):
        with self.assertRaises(ValueError):
            page_background(np.full((16, 16), 200, dtype=np.uint8), binarization='invalid')

    def test_tesseract_lang_is_forwarded(self):
        image = np.full((80, 160), 255, dtype=np.uint8)
        image[20:40, 30:70] = 0
        fake = {'level': [5], 'left': [30], 'top': [20], 'width': [5], 'height': [1]}
        with patch('src.lf_utils.image_to_data', return_value=fake) as mocked:
            get_tesseract_labels(image, 0.9, 0.7, lang='hin')
        self.assertEqual(mocked.call_args.kwargs.get('lang'), 'hin')


class DiagnoseErrorsTests(unittest.TestCase):
    def test_classifies_fragment_and_split_word(self):
        gt = np.array([[0.0, 0.0, 100.0, 30.0]])
        pred = np.array([[2.0, 2.0, 35.0, 28.0], [60.0, 2.0, 95.0, 28.0]])
        fp, fn = classify_page(gt, pred)
        self.assertEqual(fp['fragment'], 2)
        self.assertEqual(fn['split'], 1)


if __name__ == '__main__':
    unittest.main()
