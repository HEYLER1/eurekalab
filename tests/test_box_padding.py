import unittest

import numpy as np

from scripts.evaluate_box_padding import connected_ink_padding


class ConnectedInkPaddingTests(unittest.TestCase):
    def test_connected_stroke_extends_box_but_isolated_ink_does_not(self):
        ink = np.zeros((12, 12), dtype=np.uint8)
        ink[3:8, 4] = 1
        ink[2, 8] = 1

        self.assertEqual(connected_ink_padding(ink, 2, 5, 8, 4, 3), 2)
        ink[4, 4] = 0
        self.assertEqual(connected_ink_padding(ink, 2, 5, 8, 4, 3), 0)

    def test_top_of_page_needs_no_padding(self):
        ink = np.ones((12, 12), dtype=np.uint8)
        self.assertEqual(connected_ink_padding(ink, 2, 0, 8, 4, 3), 0)

    def test_cage_evidence_limits_extension_even_on_connected_ink(self):
        ink = np.zeros((10, 10), dtype=np.uint8)
        ink[2:7, 4] = 1
        evidence = np.zeros_like(ink, dtype=bool)
        evidence[4, 4] = True
        self.assertEqual(connected_ink_padding(ink, 2, 5, 6, 4, 3, evidence), 1)
