"""Characterization tests for the inherited TEXTRON box post-processing.

These tests pin the *reference* behaviour that produces the published baseline
(TP=347, FP=42, FN=26). The inherited code unpacks ``array.shape`` as
``width, height`` although NumPy returns ``(rows, columns)``, so the size
filters compare box widths against the page height and vice versa. On square
pages this is invisible; on non-square pages it changes which boxes survive.

Do not "fix" these expectations silently: a geometry correction must be an
explicitly named experiment so that the reference baseline stays reproducible.
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from src import post_processing
from src.utils import get_boxes


def text_mask(height, width, rects):
    """CAGE-style mask: text pixels are 0 (black), background 255."""
    mask = np.full((height, width), 255, np.uint8)
    for x, y, w, h in rects:
        mask[y:y + h, x:x + w] = 0
    return mask


# (rows, columns, [(x, y, w, h), ...])
WIDE = (200, 1000, [(50, 50, 30, 14), (300, 50, 140, 14), (100, 120, 20, 70)])
TALL = (1000, 200, [(20, 50, 30, 14), (20, 300, 120, 14), (20, 500, 20, 140)])


class GetBboxesReferenceTests(unittest.TestCase):
    def run_get_bboxes(self, height, width, rects):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dirs = {name: root / name for name in ('cage', 'images', 'txt', 'pred')}
            for path in dirs.values():
                path.mkdir()
            Image.fromarray(text_mask(height, width, rects)).save(dirs['cage'] / 'page.png')
            Image.new('RGB', (width, height), 'white').save(dirs['images'] / 'page.png')
            with patch.multiple(post_processing,
                                RESULTS_DIR=f"{dirs['cage']}/", INPUT_IMG_DIR=f"{dirs['images']}/",
                                OUT_TXT_DIR=f"{dirs['txt']}/", PREDICTIONS_DIR=f"{dirs['pred']}/"):
                post_processing.get_bboxes('page.png')
            self.assertTrue((dirs['pred'] / 'page_pred.jpg').is_file())
            rows = (dirs['txt'] / 'page.txt').read_text().splitlines()
            return sorted(tuple(int(v) for v in row.split()[2:]) for row in rows)

    def test_wide_page_reference_boxes(self):
        # The 140 px wide word is rejected (157 >= rows/2 = 100) while the
        # 70 px tall stroke is kept (102 < columns/4 = 250).
        self.assertEqual(self.run_get_bboxes(*WIDE), [(49, 49, 35, 22), (99, 119, 24, 102)])

    def test_tall_page_reference_boxes(self):
        # Mirror case: the wide word is kept, the 140 px tall stroke rejected.
        self.assertEqual(self.run_get_bboxes(*TALL), [(19, 49, 35, 22), (19, 299, 135, 22)])

    def test_boxes_are_expanded_by_inverse_shrink_factors(self):
        boxes = self.run_get_bboxes(400, 400, [(100, 100, 40, 20)])
        # boundingRect includes the border pixel: 42 x 22 -> int(42/0.9), int(22/0.7)
        self.assertEqual(boxes, [(99, 99, 46, 31)])


class CocoConversionTests(unittest.TestCase):
    def test_ignores_hidden_and_non_image_files(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, boxes = root / 'images', root / 'txt'
            images.mkdir()
            boxes.mkdir()
            Image.new('RGB', (12, 8), 'white').save(images / 'page.png')
            (images / '.DS_Store').write_bytes(b'\0')
            (images / 'notes.txt').write_text('not an image')
            (boxes / 'page.txt').write_text('text 1 1 2 3 4\n')
            with patch.multiple(post_processing, INPUT_IMG_DIR=f'{images}/',
                                OUT_TXT_DIR=f'{boxes}/', RESULTS_DATA_DIR=f'{root}/'):
                post_processing.coco_conversion()
            coco = json.loads((root / 'coco_output.json').read_text())
            self.assertEqual([i['file_name'] for i in coco['images']], ['page.png'])
            self.assertEqual(coco['annotations'][0]['bbox'], [1, 2, 3, 4])


class GetBoxesReferenceTests(unittest.TestCase):
    def kept(self, height, width, rects):
        image = cv2.cvtColor(text_mask(height, width, rects), cv2.COLOR_GRAY2BGR)
        labels = get_boxes(image, 0.9, 0.7, 5, 'single')
        return [labels[y + h // 2, x + w // 2] == 0 for x, y, w, h in rects]

    def test_wide_page_reference_filter(self):
        self.assertEqual(self.kept(*WIDE), [True, False, True])

    def test_tall_page_reference_filter(self):
        self.assertEqual(self.kept(*TALL), [True, True, False])


if __name__ == '__main__':
    unittest.main()
