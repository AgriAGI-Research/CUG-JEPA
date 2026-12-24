"""Check the archived PushObj counts with no simulator or model dependencies."""

import csv
import importlib.util
import io
from pathlib import Path
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("summarize", ROOT / "scripts" / "summarize.py")
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class TestSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counts = summary.read_counts(summary.DEFAULT_CSV)
        with (ROOT / "results" / "paired.csv").open(newline="", encoding="utf-8") as f:
            cls.reference = list(csv.DictReader(f))

    def test_main_table(self):
        expected = {
            "frozen": 128, "reset": 197, "persistent": 168, "cug": 193,
            "cotta_style_wm": 126,
        }
        rows = list(summary.main_table(self.counts))
        self.assertEqual([r[0] for r in rows], list(expected))
        for method, runs, successes, episodes, rate in rows:
            self.assertEqual((runs, successes, episodes), (15, expected[method], 450))
            self.assertAlmostEqual(rate, expected[method] / 450 * 100)

    def test_paired_statistics(self):
        rows = list(summary.comparisons(self.counts))
        self.assertEqual(len(rows), 7)
        self.assertEqual(len(self.reference), 7)
        for actual, expected in zip(rows, self.reference):
            self.assertEqual((actual["a"], actual["b"]), (expected["a"], expected["b"]))
            self.assertEqual(actual["paired_flows"], 15)
            for key in ("delta_pp", "exact_p", "holm_p"):
                self.assertAlmostEqual(actual[key], float(expected[key]), places=10)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "95% intervals require NumPy")
    def test_bootstrap_intervals(self):
        rows = summary.comparisons(self.counts, bootstrap=True)
        for actual, expected in zip(rows, self.reference):
            for key in ("ci_low_pp", "ci_high_pp"):
                self.assertAlmostEqual(actual[key], float(expected[key]), places=10)

    def test_input_validation_and_pairing(self):
        header, first, *rest = summary.DEFAULT_CSV.read_text(encoding="utf-8").splitlines()

        def read(lines):
            csv_text = "\n".join([header, *lines])
            with patch("builtins.open", return_value=io.StringIO(csv_text)):
                return summary.read_counts("in-memory.csv")

        self.assertEqual(read([*reversed(rest), first]), self.counts)
        for case, lines in {
            "missing": rest,
            "duplicate": [first, first, *rest],
            "wrong batch": [first.replace("main,", "extra,"), *rest],
            "wrong denominator": [first.rsplit(",", 1)[0] + ",29", *rest],
            "invalid count": [first.rsplit(",", 2)[0] + ",31,30", *rest],
        }.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                read(lines)


if __name__ == "__main__":
    unittest.main()
