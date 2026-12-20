"""Calibration-only edge cases for the optional CPU reconstruction environment."""
import importlib.util
from pathlib import Path
import unittest

HAVE_CPU = all(importlib.util.find_spec(n) is not None for n in ("numpy", "faiss"))


@unittest.skipUnless(HAVE_CPU, "Install rebuild/requirements.txt for table tests")
class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "tools/rebuilt_tables.py"
        spec = importlib.util.spec_from_file_location("rebuilt_tables", path)
        cls.tables = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.tables)

    def setUp(self):
        self.counts = {f"P{n}x{k}": 0 for n,k in self.tables.PQ}
        self.counts.update({f"H{ef}": 0 for ef in self.tables.LOW + self.tables.EF})

    def test_one_point_cutoff_uses_counts(self):
        # 17/1790 is below one percentage point, 18/1790 is above it.
        self.counts.update(H128=1611, P24x100=1629)
        low = self.tables.BANDS["low"]
        self.assertIsNone(self.tables.choose(self.counts, [128], low))
        self.counts["P24x100"] -= 1
        self.assertEqual(self.tables.choose(self.counts, [128], low), (128,24,100))

    def test_absent_band_does_not_use_inspected_anchor(self):
        choices = self.tables.settings(self.counts, "E")
        self.assertIsNone(choices["high"])
        self.assertEqual(choices["anchor98"], (256,128,400))

    def test_extended_menu_is_confined_to_E(self):
        self.counts.update(H64=1638, P48x100=1638)
        self.assertIsNone(self.tables.settings(self.counts, "D")["low"])
        choices = self.tables.settings(self.counts, "E")
        self.assertIsNone(choices["original90"])
        self.assertEqual(choices["low"], (64,48,100))

    def test_choice_prefers_midpoint_then_smaller_depth(self):
        self.counts.update(H128=1611, H256=1638, H512=1638, P24x100=1611, P48x100=1638)
        self.assertEqual(self.tables.settings(self.counts, "C")["low"], (256,48,100))


if __name__ == "__main__":
    unittest.main()
