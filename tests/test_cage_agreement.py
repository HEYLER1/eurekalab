import unittest

import numpy as np

from src import pattern_fusion


class ConnectedAgreementTests(unittest.TestCase):
    def test_accepts_entire_adjacent_component_but_not_an_island(self):
        text = np.zeros((6, 6), dtype=bool)
        text[1, 1] = True
        agreement = np.zeros_like(text)
        agreement[2, 2:5] = True
        agreement[5, 5] = True
        expected = np.zeros_like(text)
        expected[2, 2:5] = True
        np.testing.assert_array_equal(pattern_fusion.connected_agreement(text, agreement), expected)
