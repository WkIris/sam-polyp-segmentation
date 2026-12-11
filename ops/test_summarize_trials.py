import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ops.summarize_trials import summarize_trials


ARMS = (
    "baseline", "color_exchange", "hard_background", "uncertain_points", "neck_norm", "hq_fusion", "cosine",
)


class TrialSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prompts_path = self.root / "prompts.csv"
        self.split_path = self.root / "split.csv"
        self.prompts = [
            dict(image_id=f"image{index}", instance_id="", condition=condition, x0=0, y0=0, x1=4, y1=4)
            for index in range(150)
            for condition in ("exact", "jitter")
        ]
        self.write_csv(self.prompts_path, self.prompts)
        self.write_csv(self.split_path, [
            dict(image_id=f"image{index}", split="val", group_id=f"group{index//2}", width=10, height=10,
                 foreground_fraction=0.1 if index < 50 else 0.2)
            for index in range(150)
        ])

    def write_csv(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def scores(self, arm, seed, gain=0):
        self.write_csv(self.root / "scores" / arm / str(seed) / "metrics.csv", [
            dict(prompt, dice=0.75 + gain, iou=0.6, boundary_iou=0.65) for prompt in self.prompts
        ])

    def run_phase(self, phase, failed_runs=()):
        return summarize_trials(self.root, self.prompts_path, self.split_path, phase=phase, failed_runs=failed_runs)

    def test_screen_confirmation_and_combo(self):
        screen_gains = {"color_exchange": 0.01, "neck_norm": 0.01, "hq_fusion": 0.008}
        for arm in ARMS:
            self.scores(arm, 42, screen_gains.get(arm, 0))
        self.assertEqual(self.run_phase("screen")["shortlist"], ["color_exchange", "neck_norm"])

        for seed in (2026, 3407):
            self.scores("baseline", seed)
            self.scores("color_exchange", seed, 0.01)
            self.scores("neck_norm", seed, 0.009)
        checked = self.run_phase("confirm")
        self.assertEqual(checked["confirmed"], ["color_exchange", "neck_norm"])
        self.assertEqual(checked["combo_components"], ["color_exchange", "neck_norm"])
        self.assertEqual(checked["winner"], "color_exchange")

        for seed in (42, 2026, 3407):
            self.scores("combo", seed, 0.013)
        combo = self.run_phase("combo")
        self.assertEqual(combo["best_single"], "color_exchange")
        self.assertEqual(combo["winner"], "combo")

    def test_missing_requires_acknowledged_failure_and_repeats_reject_large_regression(self):
        for arm in ARMS[:-1]:
            self.scores(arm, 42, 0.01 if arm == "color_exchange" else 0)
        with self.assertRaisesRegex(ValueError, "cosine.*42"):
            self.run_phase("screen")
        failed = (("cosine", 42),)
        self.assertEqual(self.run_phase("screen", failed)["shortlist"], ["color_exchange"])

        for seed in (2026, 3407):
            self.scores("baseline", seed)
        self.scores("color_exchange", 2026, 0.025)
        self.scores("color_exchange", 3407, -0.007)
        checked = self.run_phase("confirm", failed)
        self.assertEqual(checked["confirmed"], [])
        self.assertEqual(checked["winner"], "baseline")


if __name__ == "__main__":
    unittest.main()
