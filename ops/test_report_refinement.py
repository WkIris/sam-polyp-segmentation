import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ops.report_refinement import build_report


def describe(dice, false_positive):
    values = {"dice": dice, "iou": 0.84, "boundary_iou": 0.63}
    return {"exact": values, "jitter": values, "low_fill_jitter_dice": 0.84,
            "normalized_errors": {key: {"fp_over_gt": false_positive, "fn_over_gt": 0.09}
                                  for key in ("exact", "jitter", "low_fill_jitter")}}


class RefinementReportTest(unittest.TestCase):
    def test_report_distinguishes_absolute_gate_from_matched_gate(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            scores = {arm: {str(seed): describe(dice, 0.165) for seed in (42, 2026, 3407)}
                      for arm, dice in (("e3_once", 0.91), ("e3_refined", 0.912),
                                        ("combo_once", 0.92), ("combo_refined", 0.921))}
            status = {
                "phase": "frozen", "winner": "e3_once", "eligible": [],
                "validation_images": 150, "low_fill_images": 35, "groups": 146, "scores": scores,
                "candidates": {"combo_refined": {"status": "confirmed", "passes": False,
                    "matched": "combo_once", "matched_rough_dice_mean_pp": 0.1,
                    "rough_dice_bootstrap_95ci_pp": [0.4, 1.4],
                    "mean_changes_pp": {"rough_dice": 1.1}}},
            }
            for name in ("screen", "confirm"):
                (root / f"{name}.json").write_text(json.dumps(status), encoding="utf-8")
            folder = root / "scores/e3_once/42"
            folder.mkdir(parents=True)
            (folder / "timing.json").write_text(json.dumps({"mean_ms": {
                "encode_per_image": 39.5, "pass1_per_prompt": 3.1, "refine_increment_per_prompt": 3.45,
            }}), encoding="utf-8")

            text = build_report(root, root, root / "report").read_text(encoding="utf-8")

            for label in ("保留原 E3 单遍", "未过全部门槛", "+0.10", "+1.10", "16.50%", "35 张", "39.50", "3.45"):
                self.assertIn(label, text)
            self.assertNotIn("![", text)


if __name__ == "__main__":
    unittest.main()
