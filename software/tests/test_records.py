"""Offline checks for the released tables, config files and log reader."""
import csv
import importlib.util
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect", ROOT / "scripts/collect.py")
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)


def feedback(sample, step=1, success=True):
    return json.dumps(dict(sample_idx=sample, step=step, success=success)) + "\n"


def count(text):
    with patch.object(Path, "open", return_value=io.StringIO(text)):
        return collect.count_successes(Path("example.json"))


class TestRecords(unittest.TestCase):
    def test_stream_keys(self):
        with (ROOT / "results/streams.csv").open(encoding="utf-8-sig", newline="") as source:
            keys = [(row["shape"], int(row["seed"]), row["method"]) for row in csv.DictReader(source)]
        self.assertEqual(len(keys), 75)
        self.assertCountEqual(collect.jobs(), keys)

    def test_config_identity(self):
        for method in collect.MATRIX["methods"]:
            cfg = json.loads((ROOT / f"configs/{method}.json").read_text(encoding="utf-8"))
            planner = cfg["planner"]
            adapt = planner["adapt"]
            self.assertFalse(cfg["wandb_logging"])
            self.assertEqual(cfg["n_evals"], 30)
            self.assertEqual(planner["max_iter"], 30)
            self.assertEqual(cfg["corruption_stream"], ["blur", "snp1", "snp5", "dark"])
            self.assertEqual(cfg["corruption_switch_interval"], 100)
            self.assertEqual(cfg["corruption_cycle"], 2)
            self.assertEqual(adapt["steps"], 0 if method == "frozen" else 1)
            self.assertEqual(adapt["continual_ada"], method != "reset")
            self.assertEqual(adapt["ug_enabled"], method == "cug")
            self.assertEqual(adapt["fisher_lambda"], 10 if method == "cug" else 0)
            if method == "cotta_style_wm":
                self.assertEqual(planner["_target_"], "q8_planner.CoTTAPlanner")
            else:
                self.assertEqual(planner["q2_method"], method)

    def test_valid_stops(self):
        log = "".join(feedback(0, k, False) for k in range(1, 31))
        log += "".join(feedback(1, k, k == 30) for k in range(1, 31))
        log += "".join(feedback(i) for i in range(2, 30))
        self.assertEqual(count(log), 29)

    def test_invalid_stops(self):
        for log in ("", feedback(0, 2), feedback(0) * 2, feedback(0, success="false"),
                    feedback(0, success=False) + feedback(1),
                    "".join(feedback(i) for i in range(31))):
            with self.subTest(log=log[:60]), self.assertRaises(ValueError):
                count(log)


if __name__ == "__main__":
    unittest.main()
