import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ops.summarize_zoom_pair import summarize_zoom_pair


class ZoomPairSelectionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        groups = [
            dict(image_id=str(i), split="val", group_id=str(i // 2), width=20, height=20,
                 foreground_fraction=0.10 if i < 35 else (0.35 if i < 55 else 0.20))
            for i in range(150)
        ]
        self.canonical = [
            dict(image_id=row["image_id"], instance_id="", condition=condition, x0=2, y0=2,
                 x1=16 if i < 55 else 12, y1=16 if i < 55 else 12,
                 foreground_fraction=row["foreground_fraction"])
            for i, row in enumerate(groups) for condition in ("exact", "jitter")
        ]
        # Reverse order to exercise clustering by image identity rather than row position.
        self.stress = [
            dict(row, condition=condition, x0=0, y0=0, x1=edge, y1=edge)
            for row in reversed(self.canonical[::2]) for condition, edge in (("loose15", 17), ("loose30", 19))
        ]
        self.write_csv(self.root / "val_prompts.csv", self.canonical)
        self.write_csv(self.root / "stress_prompts.csv", self.stress)
        self.write_csv(self.root / "val_groups.csv", groups)
        self.write_seed(42, crop=True)

    @staticmethod
    def write_csv(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def score(self, arm, seed, dice, *, stress=False, large_fn=2, hash_override=None):
        folder = self.root / ("stress_scores" if stress else "scores") / arm / str(seed)
        prompts = self.stress if stress else self.canonical
        self.write_csv(folder / "metrics.csv", [
            dict(row, dice=dice, iou=0.6, boundary_iou=0.65, fp_pixels=5,
                 fn_pixels=large_fn if row["foreground_fraction"] >= 0.30 else 2) for row in prompts
        ])
        weight_hash = hash_override or sha256(f"{arm}:{seed}".encode()).hexdigest()
        (folder / "score_verified.json").write_text(
            json.dumps({"rows": len(prompts), "weights_sha256": weight_hash, "mask_passes": 1}), encoding="utf-8",
        )

    def write_seed(self, seed, *, crop=False):
        for arm, dice in (("e3", .75), ("continued", .751), ("loose", .752),
                          ("pair_control", .753), ("pair_consistency", .758)):
            self.score(arm, seed, dice)
        for arm, dice in (("pair_control", .790), ("loose", .795), ("pair_consistency", .800)):
            self.score(arm, seed, dice, stress=True)
        if crop:
            self.score("crop", seed, .754)

    def test_screen_requires_both_controls_and_large_mask_recall(self):
        report = summarize_zoom_pair(self.root)
        self.assertEqual(report["eligible_arms"], ["pair_consistency"])
        self.assertEqual(report["decision"]["pair_consistency"]["main"]["status"], "passes")
        pressure = report["decision"]["pair_consistency"]["pressure"]
        self.assertEqual(pressure["status"], "passes")
        self.assertEqual(set(pressure["against"]), {"pair_control", "loose"})
        self.assertAlmostEqual(pressure["against"]["loose"]["mean_changes_pp"]["pressure_dice"], .50)
        self.assertEqual(report["decision"]["crop"]["pressure"]["status"], "not_applicable")
        self.assertEqual(report["validation"]["large_images"], 20)

        self.score("pair_consistency", 42, .805, stress=True, large_fn=6)
        failed = summarize_zoom_pair(self.root)
        self.assertEqual(failed["decision"]["pair_consistency"]["pressure"]["status"], "below_gate")

    def test_confirm_requires_repeat_only_for_eligible_arms(self):
        with self.assertRaisesRegex(ValueError, "2026"):
            summarize_zoom_pair(self.root, phase="confirm")
        for seed in (2026, 3407):
            self.write_seed(seed)
        confirmed = summarize_zoom_pair(self.root, phase="confirm")
        main = confirmed["decision"]["pair_consistency"]["main"]
        pressure = confirmed["decision"]["pair_consistency"]["pressure"]
        self.assertGreater(main["against"]["pair_control"]["rough_dice_bootstrap_95ci_pp"][0], 0)
        self.assertGreater(pressure["against"]["loose"]["pressure_dice_bootstrap_95ci_pp"][0], 0)
        self.assertEqual((main["status"], pressure["status"]), ("passes", "passes"))
        self.assertEqual(set(confirmed["scores"]["crop"]), {"42"})

    def test_rejects_pressure_scores_for_a_different_checkpoint(self):
        self.score("pair_consistency", 42, .80, stress=True, hash_override="f" * 64)
        with self.assertRaisesRegex(ValueError, "weight.*pair_consistency:42"):
            summarize_zoom_pair(self.root)


if __name__ == "__main__":
    unittest.main()
