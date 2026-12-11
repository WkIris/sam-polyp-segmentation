import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from ops.report_trials import build_report


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class TrialReportTest(unittest.TestCase):
    def test_keeps_baseline_and_labels_unqualified_visual_comparator(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, data, output = (root / name for name in ("run", "data", "report"))
            data.mkdir()
            truth = np.zeros((16, 16), dtype=np.uint8)
            truth[5:11, 5:11] = 255
            Image.fromarray(truth).save(data / "truth.png")
            Image.new("RGB", (16, 16), "#772540").save(data / "image.png")
            prompts = [dict(image_id=case, instance_id="", condition="jitter", image_path="image.png",
                            mask_path="truth.png", x0=4, y0=4, x1=12, y1=12)
                       for case in ("overshoot", "missed")]
            write_csv(run / "val_prompts.csv", prompts)
            for arm, rough_dice in (("baseline", 0.88), ("hq_fusion", 0.884)):
                directory = run / "scores" / arm / "42"
                (directory / "masks").mkdir(parents=True)
                rows = []
                for index, prompt in enumerate(prompts):
                    filename = f"masks/mask_{index:04d}.png"
                    prediction = truth if arm != "baseline" else np.full_like(truth, 255 * (not index))
                    Image.fromarray(prediction).save(directory / filename)
                    rows.append(dict(prompt, mask_path=filename, dice=0.3, iou=0.2, boundary_iou=0.1,
                                     fp_pixels=220 if index == 0 else 0, fn_pixels=36 if index == 1 else 0))
                write_csv(directory / "metrics.csv", rows)
                exact = {"count": 2, "dice": rough_dice, "iou": 0.82, "boundary_iou": 0.67}
                (directory / "summary.json").write_text(json.dumps({"exact": exact, "jitter": exact}))
            (run / "confirm.json").write_text(json.dumps({"winner": "baseline", "shortlist": []}))
            (run / "failures.json").write_text(json.dumps({"cosine:42": "simulated failure"}))
            write_csv(run / "reference_history.csv", [{"epoch": 1, "total_seconds": 120}])
            write_csv(run / "training/hq_fusion/42/history.csv", [{"epoch": 1, "total_seconds": 129,
                       "peak_allocated_mib": 2048}])

            report = build_report(run, data, output).read_text(encoding="utf-8")

            self.assertIn("保留原 E3", report)
            self.assertIn("首轮粗框 Dice 最高", report)
            self.assertIn("88.40%", report)
            self.assertIn("simulated failure", report)
            self.assertIn("2.15 分钟", report)
            self.assertIn("overshoot", report)
            self.assertIn("missed", report)
            with Image.open(output / "failure_comparison.jpg") as figure:
                self.assertGreater(figure.width, 1000)


if __name__ == "__main__":
    unittest.main()
