import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from sam_polyp.data import Prompt, Sample
from sam_polyp.evaluate import boundary_iou, evaluate_rows


class BoundaryIoUTest(unittest.TestCase):
    def test_identical_disjoint_and_empty_masks(self):
        mask = np.eye(4, dtype=bool)
        empty = np.zeros_like(mask)
        self.assertEqual(boundary_iou(mask, mask), 1)
        self.assertEqual(boundary_iou(mask, np.fliplr(mask)), 0)
        self.assertEqual(boundary_iou(mask, empty), 0)
        self.assertEqual(boundary_iou(empty, empty), 1)
        with self.assertRaises(ValueError):
            boundary_iou(mask, empty[:2])

    def test_border_counts_as_a_boundary(self):
        truth = np.ones((5, 5), dtype=bool)
        pred = np.zeros_like(truth)
        pred[:3, :3] = True
        self.assertEqual(boundary_iou(pred, truth), 5 / 19)

    def test_matches_repeated_square_erosion_at_radius_two(self):
        truth = np.zeros((64, 64), dtype=bool)
        truth[:45, :42] = True
        truth[15:26, 11:19] = False
        pred = np.roll(truth, 2, axis=1)

        def reference_boundary(mask):
            current = mask
            for _ in range(2):
                padded = np.pad(current, 1)
                current = np.logical_and.reduce([
                    padded[y : y + 64, x : x + 64] for y in range(3) for x in range(3)
                ])
            return mask & ~current

        pred_edge, truth_edge = reference_boundary(pred), reference_boundary(truth)
        expected = (pred_edge & truth_edge).sum() / (pred_edge | truth_edge).sum()
        self.assertEqual(boundary_iou(pred, truth), expected)

    def test_opt_in_adds_output_and_means_by_condition(self):
        class FixedMaskModel:
            def eval(self):
                return self

            def encode(self, pixels):
                return None

            def decode(self, embedding, shape, box):
                logits = torch.ones(shape)
                if box[0] > 0:
                    logits[3:, :] = -1
                    logits[:, 3:] = -1
                return logits

        with TemporaryDirectory() as directory:
            root = Path(directory)
            image_path, mask_path = root / "image.png", root / "mask.png"
            Image.new("RGB", (5, 5)).save(image_path)
            Image.new("L", (5, 5), 255).save(mask_path)
            sample1 = Sample("first", None, image_path, mask_path)
            sample2 = Sample("second", None, image_path, mask_path)
            prompts = [
                Prompt(sample1, "exact", (0, 0, 4, 4)),
                Prompt(sample1, "jitter", (1, 0, 4, 4)),
                Prompt(sample2, "exact", (1, 0, 4, 4)),
            ]
            common = dict(device=torch.device("cpu"), precision="fp32")
            regular = evaluate_rows(FixedMaskModel(), prompts, output=root / "regular", **common)
            optional = evaluate_rows(
                FixedMaskModel(), prompts, output=root / "optional", with_boundary_iou=True, **common
            )

            for condition, expected in (("exact", (1 + 5 / 19) / 2), ("jitter", 5 / 19)):
                self.assertNotIn("boundary_iou", regular[condition])
                self.assertEqual(optional[condition].pop("boundary_iou"), expected)
                self.assertEqual(optional[condition], regular[condition])
            with (root / "regular" / "metrics.csv").open(newline="") as handle:
                rows = csv.DictReader(handle)
                self.assertNotIn("boundary_iou", rows.fieldnames)
            with (root / "optional" / "metrics.csv").open(newline="") as handle:
                scores = [float(row["boundary_iou"]) for row in csv.DictReader(handle)]
                self.assertEqual(scores, [1, 5 / 19, 5 / 19])


if __name__ == "__main__":
    unittest.main()
