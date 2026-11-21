import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_primary import FULL_C, HALF_C, REFERENCES, validate_inputs


class ReplayInputsTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({"cell": sorted(HALF_C | FULL_C), "id": "run-1",
                                  "landmark": 300, "source_row": range(8)})
        self.references = pd.DataFrame({"ref": sorted(REFERENCES)})

    def test_requires_every_registered_comparison_once(self):
        validate_inputs(self.rows, self.references.iloc[::-1])
        for refs in (self.references.iloc[:0], self.references.iloc[1:],
                     pd.concat([self.references, self.references.iloc[:1]])):
            with self.subTest(refs=refs.ref.tolist()), self.assertRaisesRegex(ValueError, "reference"):
                validate_inputs(self.rows, refs)

    def test_rejects_replaced_cell_and_duplicate_observations(self):
        with self.assertRaisesRegex(ValueError, "cell IDs"):
            validate_inputs(self.rows.replace({"CS2-38": "unknown"}), self.references)
        duplicate = self.rows.iloc[:1].copy()
        duplicate["source_row"] = 8
        with self.assertRaisesRegex(ValueError, "keys"):
            validate_inputs(pd.concat([self.rows, duplicate]), self.references)
        with self.assertRaisesRegex(ValueError, "keys"):
            validate_inputs(self.rows.assign(source_row=0), self.references)
