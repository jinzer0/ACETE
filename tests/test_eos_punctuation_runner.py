from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_eos_punctuation.py"
SPEC = importlib.util.spec_from_file_location("run_eos_punctuation", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class EosPunctuationRunnerTests(unittest.TestCase):
    def test_common_priority_filters_to_excluded_policy(self):
        included = torch.tensor([False, True, True, True, True, False])
        excluded = torch.tensor([False, True, False, True, False, False])
        priority = runner.random_priority(included, 418)
        filtered = [index for index in priority if bool(excluded[index])]

        self.assertCountEqual(priority, [1, 2, 3, 4])
        self.assertEqual(filtered, [index for index in priority if index in {1, 3}])

    def test_top_selection_is_stable_and_thresholded(self):
        scores = torch.tensor([0.0, 0.7, 0.7, -0.1, 0.4])
        mask = torch.tensor([False, True, True, True, True])
        self.assertEqual(runner.selected_top(scores, mask, 3, 0.0), [1, 2, 4])

    def test_completed_case_rejects_missing_image(self):
        with tempfile.TemporaryDirectory() as directory:
            case_dir = Path(directory)
            runner.write_json(
                case_dir / "records.json",
                {
                    "case_id": "case-1",
                    "config_fingerprint": "abc",
                    "records": [
                        {"arm": arm, "image": f"{arm}.png"}
                        for arm in runner.ARMS
                    ],
                },
            )
            self.assertFalse(runner.completed_case(case_dir, "case-1", "abc"))

    def test_completed_case_accepts_root_relative_record_path(self):
        with tempfile.TemporaryDirectory() as directory:
            case_dir = Path(directory)
            for arm in runner.ARMS:
                Image.new("RGB", (512, 512), (0, 127, 255)).save(case_dir / f"{arm}.png")
            runner.write_json(
                case_dir / "records.json",
                {
                    "case_id": "case-1",
                    "config_fingerprint": "abc",
                    "records": [
                        {
                            "arm": arm,
                            "image": f"cases/hash/{arm}.png",
                            "image_file": f"{arm}.png",
                            "status": "completed",
                        }
                        for arm in runner.ARMS
                    ],
                },
            )
            self.assertTrue(runner.completed_case(case_dir, "case-1", "abc"))

    def test_image_stats_records_endpoint_saturation(self):
        stats = runner.image_stats(Image.new("RGB", (2, 1), (0, 127, 255)))
        self.assertEqual(stats["channel_min"], [0, 127, 255])
        self.assertAlmostEqual(stats["endpoint_saturation_fraction"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
