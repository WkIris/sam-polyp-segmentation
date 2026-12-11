import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ops.report_combinations import build_report


def score(dice, fp=0.25, fn=0.10):
    metrics = {"dice": dice, "iou": 0.85, "boundary_iou": 0.63}
    return {"exact": metrics, "jitter": metrics, "low_fill_jitter_dice": dice - 0.05,
            "normalized_errors": {"low_fill_jitter": {"fp_over_gt": fp, "fn_over_gt": fn}}}


class CombinationReportTest(unittest.TestCase):
    def test_keeps_old_reference_and_reports_all_candidates_and_normalized_errors(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            screen = {
                "validation": {"images": 150, "groups": 146, "low_fill_images": 35},
                "baseline_seed42": score(0.93),
                "references_seed42": {"cosine": score(0.94), "neck_norm": score(0.925)},
                "screening": {
                    "cosine_neck": {"status": "below_gate", "scores": score(0.932)},
                    "low_fill": {"status": "below_gate", "scores": score(0.931, 0.1234, 0.0567)},
                    "cosine_low_fill": {"status": "failed"},
                },
                "shortlist": [],
            }
            (root / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
            (root / "confirm.json").write_text(json.dumps({"winner": "baseline"}), encoding="utf-8")

            content = build_report(root, root, root, root / "report").read_text(encoding="utf-8")

            self.assertIn("保留原 E3", content)
            for text in ("颈部归一化", "余弦 + 颈部归一化", "低填充加权", "余弦 + 低填充加权",
                         "35 张", "12.34%", "5.67%", "失败"):
                self.assertIn(text, content)
            self.assertNotIn("![", content)


if __name__ == "__main__":
    unittest.main()
