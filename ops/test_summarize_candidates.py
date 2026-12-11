import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ops.summarize_candidates import summarize_candidates


class CandidateEvaluationTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.canonical = [
            dict(image_id=str(index), instance_id="", condition=condition, x0=1, y0=1, x1=5, y1=5)
            for index in range(150) for condition in ("exact", "jitter")
        ]
        self.stress = [
            dict(image_id=str(index), instance_id="", condition=condition, x0=0, y0=0, x1=bound, y1=bound)
            for index in range(150) for condition, bound in (("loose15", 6), ("loose30", 7))
        ]
        self.write_csv(self.root / "val_prompts.csv", self.canonical)
        self.write_csv(self.root / "stress_prompts.csv", self.stress)
        self.write_csv(self.root / "val_groups.csv", [
            dict(image_id=str(index), split="val", group_id=str(index//2), width=10, height=10,
                 foreground_fraction=0.1 if index < 35 else 0.2) for index in range(150)
        ])
        for seed in (42, 2026, 3407):
            for arm, dice in (("e3", 0.75), ("combo", 0.755), ("continued", 0.76)):
                self.save_score(arm, seed, dice)
        self.save_score("loose", 42, 0.76)
        self.save_score("loose", 42, {"loose15": 0.764, "loose30": 0.776}, stress=True)
        self.save_score("continued", 42, 0.76, stress=True)

    @staticmethod
    def write_csv(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def save_score(self, arm, seed, dice, *, stress=False, boundary_iou=0.65, hash_override=None):
        prompts = self.stress if stress else self.canonical
        folder = self.root / ("stress_scores" if stress else "scores") / arm / str(seed)
        rows = [dict(prompt, dice=dice[prompt["condition"]] if isinstance(dice, dict) else dice,
                     iou=0.60, boundary_iou=boundary_iou) for prompt in prompts]
        self.write_csv(folder / "metrics.csv", rows)
        digest = hash_override or sha256(f"{arm}:{seed}".encode()).hexdigest()
        (folder / "score_verified.json").write_text(
            json.dumps({"rows": len(rows), "weights_sha256": digest, "mask_passes": 1}), encoding="utf-8",
        )

    def test_screen_uses_three_seeds_for_continuation_and_equal_weight_for_pressure(self):
        result = summarize_candidates(self.root, phase="screen")
        self.assertTrue(result["continue_to_control"])
        self.assertTrue(result["continue_loose"])
        self.assertEqual(result["canonical"]["continued_vs_e3"]["status"], "confirmed")
        self.assertAlmostEqual(result["stress"]["screen"]["mean_changes_pp"]["pressure_dice"], 1.0)
        self.assertAlmostEqual(result["stress"]["screen"]["seed_scores"]["42"]["loose"]["loose30"]["dice"], 0.776)
        self.assertFalse(result["controls"]["continued"]["matched_control_available"])

    def test_confirm_requires_triggered_rows_and_can_keep_pressure_only_evidence(self):
        with self.assertRaisesRegex(ValueError, "e3_continued"):
            summarize_candidates(self.root, phase="confirm")
        for seed in (42, 2026, 3407):
            self.save_score("e3_continued", seed, 0.758)
        for seed in (2026, 3407):
            self.save_score("loose", seed, 0.76, boundary_iou=0.64)
            self.save_score("loose", seed, 0.772, stress=True)
            self.save_score("continued", seed, 0.76, stress=True)
        confirmed = summarize_candidates(self.root, phase="confirm")
        self.assertEqual(confirmed["stress"]["classification"], "pressure_only")
        self.assertEqual(confirmed["canonical"]["loose_vs_e3"]["status"], "below_gate")
        self.assertTrue(confirmed["controls"]["continued"]["matched_control_available"])
        self.assertTrue(confirmed["canonical"]["continued_vs_e3_continued"]["diagnostic_only"])

    def test_rejects_a_mismatched_pressure_checkpoint(self):
        self.save_score("loose", 42, 0.78, stress=True, hash_override="f" * 64)
        with self.assertRaisesRegex(ValueError, "weight.*loose:42"):
            summarize_candidates(self.root, phase="screen")


if __name__ == "__main__":
    unittest.main()
