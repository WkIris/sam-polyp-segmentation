import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from sam_polyp.data import Prompt, Sample
from sam_polyp.evaluate import evaluate_rows


class CountingModel:
    def __init__(self):
        self.encodes = 0
        self.legacy_decodes = 0
        self.two_pass_decodes = 0

    def eval(self):
        return self

    def encode(self, pixels):
        self.encodes += 1
        return self.encodes

    def decode(self, embedding, original_size, box):
        self.legacy_decodes += 1
        return torch.full(original_size, -2.0)

    def decode_passes(self, embedding, original_size, box, passes=1, *, on_pass_complete=None):
        self.two_pass_decodes += 1
        self.test_passes = passes
        first = torch.full(original_size, -2.0)
        if on_pass_complete is not None:
            on_pass_complete(1)
        refined = first.clone()
        refined[int(box[1]), int(box[0])] = 2
        if on_pass_complete is not None:
            on_pass_complete(2)
        return first, refined


class TwoPassEvaluationTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        image1, image2 = (self.directory / f"image_{index}.png" for index in (1, 2))
        mask1, mask2 = (self.directory / f"truth_{index}.png" for index in (1, 2))
        for path in (image1, image2):
            Image.new("RGB", (2, 2)).save(path)
        Image.fromarray(np.array([[255, 0], [0, 0]], np.uint8)).save(mask1)
        Image.fromarray(np.array([[0, 0], [0, 255]], np.uint8)).save(mask2)
        self.prompts = [
            Prompt(Sample("a", "first", image1, mask1), "exact", (0, 0, 1, 1)),
            Prompt(Sample("b", "first", image2, mask1), "jitter", (0, 0, 1, 1)),
            Prompt(Sample("a", "second", image1, mask2), "exact", (1, 1, 1, 1)),
        ]
        self.common = dict(device=torch.device("cpu"), precision="fp32")

    def test_compare_reuses_embeddings_and_times_both_passes_in_manifest_order(self):
        model = CountingModel()
        target = self.directory / "comparison"
        result = evaluate_rows(
            model, self.prompts, output=target, mask_passes=2, compare_passes=True,
            with_boundary_iou=True, save_masks=True, preview=2, **self.common,
        )
        self.assertEqual((model.encodes, model.legacy_decodes, model.two_pass_decodes), (2, 0, 3))
        self.assertEqual(model.test_passes, 2)
        self.assertEqual(result["pass1"]["exact"]["dice"], 0)
        self.assertEqual(result["pass2"]["exact"]["dice"], 1)
        self.assertEqual(result["pass2"]["jitter"]["boundary_iou"], 1)
        expected_order = [(p.sample.image_id, p.sample.instance_id, p.condition) for p in self.prompts]
        for name in ("pass1", "pass2"):
            folder = target / name
            self.assertTrue((folder / "sample_01.jpg").is_file())
            with (folder / "metrics.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(row["image_id"], row["instance_id"], row["condition"]) for row in rows], expected_order)
            for row in rows:
                self.assertTrue((folder / row["mask_path"]).is_file())
        timing = json.loads((target / "timing.json").read_text(encoding="utf-8"))
        self.assertEqual(len(timing["encode"]), 2)
        self.assertEqual([(row["image_id"], row["instance_id"], row["condition"]) for row in timing["decode"]], expected_order)
        self.assertFalse(timing["cuda_synchronized"])
        self.assertTrue(all(row["pass1_ms"] >= 0 and row["refine_increment_ms"] >= 0 for row in timing["decode"]))

    def test_final_only_uses_existing_output_shape_and_default_calls_legacy_decode(self):
        target = self.directory / "final"
        model = CountingModel()
        first = evaluate_rows(model, self.prompts, **self.common)
        self.assertEqual(model.legacy_decodes, 3)
        self.assertEqual(model.two_pass_decodes, 0)
        refined = evaluate_rows(model, self.prompts, output=target, mask_passes=2, **self.common)
        self.assertEqual(model.two_pass_decodes, 3)
        self.assertEqual(first["jitter"]["dice"], 0)
        self.assertEqual(refined["jitter"]["dice"], 1)
        self.assertTrue((target / "metrics.csv").is_file())
        self.assertFalse((target / "pass2").exists())
        self.assertFalse((target / "timing.json").exists())
        with self.assertRaises(ValueError):
            evaluate_rows(model, self.prompts, output=target, compare_passes=True, **self.common)


if __name__ == "__main__":
    unittest.main()
