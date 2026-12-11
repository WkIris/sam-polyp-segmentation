import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ops.summarize_combinations import summarize_combinations


class CombinationSelectionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        base = Path(directory.name)
        self.run = base / "run"
        self.reference = base / "reference"
        self.prompts = base / "val_prompts.csv"
        self.groups = base / "val_groups.csv"
        self.rows = [
            dict(image_id=f"image{index}", instance_id="", condition=condition,
                 x0=0, y0=0, x1=4, y1=4, foreground_fraction=0.1 if index < 50 else 0.2)
            for index in range(150) for condition in ("exact", "jitter")
        ]
        self.write_csv(self.prompts, self.rows)
        self.write_csv(self.groups, [
            dict(image_id=row["image_id"], split="val", group_id=f"group{index//2}", width=10, height=10,
                 foreground_fraction=row["foreground_fraction"])
            for index, row in enumerate(self.rows[::2])
        ])
        for arm, gain in (("baseline", 0), ("cosine", 0.010), ("neck_norm", 0.012)):
            self.scores(self.reference, arm, 42, gain)
        for arm, gain in (("cosine_neck", 0.013), ("low_fill", 0.009), ("cosine_low_fill", 0.015)):
            self.scores(self.run, arm, 42, gain)

    @staticmethod
    def write_csv(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def scores(self, root, arm, seed, gain):
        self.write_csv(root / "scores" / arm / str(seed) / "metrics.csv", [
            dict(row, dice=0.75 + gain, iou=0.60, boundary_iou=0.65,
                 fp_pixels=2 if index < 100 else 6, fn_pixels=1 if index < 100 else 2)
            for index, row in enumerate(self.rows)
        ])

    def summarize(self, phase="screen", failed_runs=()):
        return summarize_combinations(self.run, self.reference, self.prompts, self.groups,
                                      phase=phase, failed_runs=failed_runs)

    def test_screen_compares_each_combo_to_its_stronger_constituent(self):
        report = self.summarize()
        self.assertEqual(report["shortlist"], ["cosine_low_fill"])
        compared = report["screening"]["cosine_neck"]
        self.assertEqual(compared["status"], "below_gate")
        self.assertEqual(compared["against_best_constituent"]["arm"], "neck_norm")
        self.assertAlmostEqual(compared["against_best_constituent"]["rough_dice_change_pp"], 0.10)
        errors = report["baseline_seed42"]["normalized_errors"]
        self.assertAlmostEqual(errors["low_fill_jitter"]["fp_over_gt"], 0.2)
        self.assertAlmostEqual(errors["jitter"]["fp_over_gt"], (50 * 0.2 + 100 * 0.3) / 150)

    def test_confirmation_uses_fresh_matching_baselines_and_retains_original_on_failure(self):
        for seed in (2026, 3407):
            self.scores(self.run, "baseline", seed, 0)
            self.scores(self.run, "cosine_low_fill", seed, 0.012)
        report = self.summarize("confirm")
        self.assertEqual(report["winner"], "cosine_low_fill")
        self.assertEqual(report["confirmed"], ["cosine_low_fill"])
        winner = report["confirmation"][report["winner"]]
        self.assertEqual(winner["against_best_constituent"]["seed"], 42)
        self.assertGreater(winner["rough_dice_bootstrap_95ci_pp"][0], 0)
        self.assertAlmostEqual(winner["seed_scores"]["3407"]["normalized_errors"]["jitter"]["fn_over_gt"], 0.1)

        self.scores(self.run, "cosine_low_fill", 3407, -0.007)
        report = self.summarize("confirm")
        self.assertEqual(report["winner"], "baseline")
        self.assertEqual(report["confirmed"], [])

    def test_failed_low_fill_no_longer_supplies_a_constituent_baseline(self):
        result = self.summarize(failed_runs=[("low_fill", 42)])
        self.assertEqual(result["screening"]["low_fill"]["status"], "failed")
        self.assertEqual(result["screening"]["cosine_low_fill"]["status"], "missing_constituent")
        self.assertEqual(result["shortlist"], [])


if __name__ == "__main__":
    unittest.main()
