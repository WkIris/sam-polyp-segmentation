import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import unquote, urlsplit

from ops.report_zoom_pair import build_report, select_failure_cases


def score(image_id, *, dice, fp, fn, condition="loose30"):
    return {"image_id": image_id, "instance_id": "", "condition": condition,
            "x0": "1", "y0": "2", "x1": "50", "y1": "60", "dice": str(dice),
            "fp_pixels": str(fp), "fn_pixels": str(fn)}


class ZoomPairReportTest(unittest.TestCase):
    def test_examples_are_paired_by_geometry_and_selected_from_control_errors(self):
        control = [score("extra", dice=0.68, fp=200, fn=3), score("missed", dice=0.59, fp=4, fn=230),
                   score("mild", dice=0.92, fp=60, fn=2), score("exact", dice=0.2, fp=400, fn=0, condition="exact")]
        candidate = [score("mild", dice=1.0, fp=0, fn=0), score("missed", dice=0.65, fp=40, fn=180),
                     score("extra", dice=0.62, fp=240, fn=4), score("exact", dice=1.0, fp=0, fn=0, condition="exact")]
        examples = select_failure_cases(control, candidate, "loose30")
        self.assertEqual([(direction, left["image_id"], right["dice"]) for direction, left, right in examples],
                         [("多分", "extra", "0.62"), ("漏分", "missed", "0.65")])
        candidate[0]["x0"] = "2"
        with self.assertRaises(ValueError):
            select_failure_cases(control, candidate, "loose30")

    def test_incomplete_confirmation_is_distinguished_from_passed_screen(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = {
                "phase": "screen", "eligible_arms": ["pair_consistency"],
                "validation": {"images": 150, "groups": 146, "low_fill_images": 35,
                               "large_images": 39, "standard_rows": 300, "stress_rows": 300},
                "decision": {"pair_consistency": {"main": {"status": "below_gate", "seeds": [42],
                    "against": {"e3": {"mean_changes_pp": {"rough_dice": 0.21}}}},
                    "pressure": {"status": "passes", "seeds": [42], "against": {"pair_control": {
                        "mean_changes_pp": {"pressure_dice": 0.63, "large_loose30_recall": -0.12}}}}}},
                "scores": {"pair_consistency": {"42": {"jitter": {"dice": 0.935},
                                                      "large_loose30": {"recall": 0.895}}}},
            }
            (root / "screen.json").write_text(json.dumps(record), encoding="utf-8")
            (root / "run_info.json").write_text(json.dumps({"gpu": "RTX 3090", "compute_limit_seconds": 5400,
                "started": "2026-11-30T16:30:12+00:00", "status": "running"}), encoding="utf-8")
            (root / "exit.status").write_text("124\n", encoding="utf-8")
            output = root / "report.md"
            report = build_report(root, output).read_text(encoding="utf-8")
            for item in ("复验尚未完成", "+0.63", "-0.12", "93.50%", "RTX 3090", "90 分钟",
                         "北京时间 2026-12-01 00:30:12", "达到计算上限", "退出码 124"):
                self.assertIn(item, report)
            self.assertNotIn("通过三种子复验", report)

    def test_report_reads_verified_example_counts_and_rejects_changed_csv(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            receipts = {}
            for arm, row in (("pair_control", score("a", dice=.80, fp=15, fn=2)),
                             ("pair_consistency", score("a", dice=.90, fp=8, fn=3))):
                path = root / "stress_scores" / arm / "42" / "metrics.csv"
                path.parent.mkdir(parents=True)
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
                receipts[arm] = {"42": {"metrics": path.relative_to(root).as_posix(),
                                         "metrics_sha256": sha256(path.read_bytes()).hexdigest()}}
            screen = {"validation": {"images": 150, "groups": 146, "standard_rows": 300, "stress_rows": 300,
                                     "low_fill_images": 35, "large_images": 40},
                      "receipts": {"stress_scores": receipts}}
            (root / "screen.json").write_text(json.dumps(screen), encoding="utf-8")
            output = root / "report.md"
            report = build_report(root, output).read_text(encoding="utf-8")
            self.assertIn("`a` | 80.00% → 90.00% | 15 → 8 | 2 → 3", report)
            path.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                build_report(root, output)

    def test_final_file_can_record_that_no_repeat_was_triggered(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = {
                "phase": "screen", "eligible_arms": [],
                "validation": {"images": 150, "groups": 146, "standard_rows": 300, "stress_rows": 300,
                               "low_fill_images": 35, "large_images": 40},
                "decision": {"crop": {"main": {"status": "below_gate", "seeds": [42], "against": {"e3": {}}}}},
            }
            (root / "screen.json").write_text(json.dumps(record), encoding="utf-8")
            (root / "final.json").write_text(json.dumps(dict(record, phase="confirm")), encoding="utf-8")
            text = build_report(root, root / "report.md").read_text(encoding="utf-8")
            self.assertIn("没有触发三种子追加训练", text)
            self.assertIn("| 首轮 · 训练时局部放大", text)
            self.assertNotIn("| 三种子复验 · 训练时局部放大", text)
            self.assertIn("本轮没有新增交给 B 的候选", text)
            self.assertIn("'--trial', 'neck_norm', '--trial', $trial", text)
            self.assertIn("'--learning-rate', '1e-5', '--seed', $seed, '--epochs', 3", text)
            self.assertIn("[首轮筛选记录](screen.json)", text)
            self.assertIn("[最终评定记录](final.json)", text)
            self.assertNotIn("[运行记录](run_info.json)", text)

    def test_diagnostics_and_report_links_use_files_that_ship_with_the_report(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "staging"
            root.mkdir()
            publish = root.parent / "published"
            publish.mkdir()
            output = publish / "report.md"
            evidence = publish / "evidence files.zip"
            evidence.touch()
            panel = publish / "mask examples.jpg"
            panel.touch()
            record = {"validation": {"images": 150, "groups": 146, "standard_rows": 300, "stress_rows": 300,
                                     "low_fill_images": 35, "large_images": 40}}
            (root / "screen.json").write_text(json.dumps(record), encoding="utf-8")
            small = {"subgroup": {"count": 37, "threshold_tokens": 16}, "seeds": {"42": {
                "continued": {"dice": .95, "boundary_iou": .765}, "crop": {"dice": .951, "boundary_iou": .77},
                "changes_pp": {"dice": .1, "boundary_iou": .5}}}}
            (root / "zoom_pair_diagnostics.json").write_text(json.dumps(small), encoding="utf-8")
            text = build_report(root, output, evidence=evidence, panel=panel).read_text(encoding="utf-8")
            for label in ("37 张小目标图", "1 个配对种子", "95.00% → 95.10%", "+0.10 / +0.50"):
                self.assertIn(label, text)
            links = {unquote(path) for path in re.findall(r"\]\(([^)]+)\)", text) if not urlsplit(path).scheme}
            self.assertEqual(links, {evidence.name, panel.name})
            self.assertTrue(all((publish / link).is_file() for link in links))
            panel.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "Missing linked"):
                build_report(root, output, evidence=evidence, panel=panel)

    def test_cloud_cap_before_screen_creates_incomplete_report(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "run_info.json").write_text(json.dumps({"started": "invalid", "status": "running"}), encoding="utf-8")
            (root / "exit.status").write_text("137\n", encoding="utf-8")
            report = build_report(root, root / "report.md").read_text(encoding="utf-8")
            for item in ("首轮筛选尚未完成", "退出码 137", "运行开始时间 `invalid`", "[退出状态](exit.status)"):
                self.assertIn(item, report)
            self.assertNotIn("未达标", report)


if __name__ == "__main__":
    unittest.main()
