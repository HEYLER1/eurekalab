import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import main as reference
from spear.spear.cage import Cage
from spear.spear.labeling import LFSet, PreLabels
from src.config import QUALITY_GUIDE, TEXT_CLASSES_FILE, lab_funcs
from src.pattern_fusion import build_pattern_table, fuse_patterns


class PatternFusionTests(unittest.TestCase):
    def test_matches_pixel_pipeline_for_every_pattern_and_multiple_checkpoints(self):
        # Repeat and shuffle the patterns; use both binary and 0/255 masks.
        codes = np.random.default_rng(7).permutation(np.tile(np.arange(16), 4)).reshape(8, 8)
        masks = [((codes >> shift) & 1) * scale for shift, scale in zip([3, 2, 1, 0], [1, 255, 1, 1])]
        signals = SimpleNamespace(**dict(zip(['DOCTR', 'TESSERACT', 'CONTOUR', 'SEGMENTATION'], masks)))
        rules = LFSet('baseline')
        rules.add_lf_list([getattr(reference, fn) for fn in lab_funcs])
        pixels = np.indices(codes.shape).reshape(2, -1).T
        data = PreLabels(name='tiny', data=pixels, rules=rules, num_classes=2, labels_enum=reference.pixelLabels)
        with tempfile.TemporaryDirectory() as directory:
            samples = str(Path(directory) / 'samples.pkl')
            with patch.object(reference, 'lf', signals):
                data.generate_pickle(samples)
            cage = Cage(TEXT_CLASSES_FILE, 8)
            decisions = []
            for seed in (1, 2):
                with self.subTest(checkpoint=seed):
                    cage.theta = torch.randn((2, 8), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
                    checkpoint = str(Path(directory) / f'params-{seed}.pkl')
                    cage.save_params(checkpoint)
                    expected = cage.predict_proba(samples, qc=np.array(QUALITY_GUIDE)).argmax(axis=1)
                    table = build_pattern_table(checkpoint, TEXT_CLASSES_FILE, QUALITY_GUIDE, lab_funcs)
                    output = fuse_patterns(table, *masks)
                    np.testing.assert_array_equal(output, expected.reshape(codes.shape) * 255)
                    self.assertEqual(output.dtype, np.uint8)
                    decisions.append(table)
            self.assertFalse(np.array_equal(*decisions))

    def test_rejects_changed_lf_order_and_mismatched_mask_shapes(self):
        with self.assertRaises(ValueError):
            build_pattern_table('unused', TEXT_CLASSES_FILE, QUALITY_GUIDE, lab_funcs[::-1])
        masks = [np.ones((2, 2), dtype=bool)] * 3 + [np.ones((1, 2), dtype=bool)]
        with self.assertRaises(ValueError):
            fuse_patterns(np.zeros(16, dtype=np.uint8), *masks)
