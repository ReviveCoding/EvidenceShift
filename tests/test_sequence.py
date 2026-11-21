import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "es_standard/src"))
from shared import sequence


class DischargeHistoryTest(unittest.TestCase):
    def test_interleaved_histories_do_not_cross_discharge_boundaries(self):
        rows = pd.DataFrame({"cell": ["A", "B", "A", "B", "A", "A", "A", "A"],
                             "id": [1, 1, 1, 1, 1, 1, 1, 2]})
        features = np.arange(len(rows))[:, None]
        expected = [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 2], [1, 1, 1, 3],
                    [0, 0, 2, 4], [0, 2, 4, 5], [2, 4, 5, 6], [7, 7, 7, 7]]
        np.testing.assert_array_equal(sequence(rows, features)[:, :, 0], expected)

    def test_incomplete_ids_use_only_the_current_row(self):
        rows = pd.DataFrame({"cell": ["A", "A", None, None], "id": [None, None, 1, 1]})
        features = np.arange(len(rows))[:, None]
        expected = np.repeat(features, 4, axis=1).astype(np.float32)
        np.testing.assert_array_equal(sequence(rows, features)[:, :, 0], expected, strict=True)
        self.assertEqual(sequence(rows.iloc[:0], features[:0]).shape, (0, 4, 1))
