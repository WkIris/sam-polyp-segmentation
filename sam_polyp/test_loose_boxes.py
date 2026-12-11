import hashlib
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
from PIL import Image

from sam_polyp.data import Sample, jitter_box, make_stress_prompts, read_prompts, tight_box, validate_box
from sam_polyp.train import training_box, trial_settings


class LooseBoxesTest(unittest.TestCase):
    def test_training_keeps_old_jitter_and_changes_only_the_selected_samples(self):
        truth = np.zeros((140, 200), dtype=bool)
        truth[45:95, 65:125] = True
        sample = Sample("interior", None, Path("image.png"), Path("mask.png"))
        exact = tight_box(truth)
        selected = 0

        for seed in (42, 137):
            for epoch in range(1, 33):
                legacy = jitter_box(truth, exact, seed=seed, key=f"train:{epoch}:{sample.image_id}")
                self.assertEqual(training_box("E3", sample, truth, seed, epoch), legacy)
                self.assertEqual(training_box("E1", sample, truth, seed, epoch), exact)
                digest = hashlib.sha256(f"sam-polyp-loose-box-v1:{seed}:{epoch}:{sample.image_id}".encode()).digest()
                rng = random.Random(int.from_bytes(digest, "big"))
                expected = legacy
                if rng.random() < 0.25:
                    selected += 1
                    left, top, right, bottom = [rng.uniform(0.10, 0.25) for _ in range(4)]
                    expected = (
                        65 - round(60 * left), 45 - round(50 * top),
                        124 + round(60 * right), 94 + round(50 * bottom),
                    )
                actual = training_box("E3", sample, truth, seed, epoch, loose_boxes=True)
                self.assertEqual(actual, expected)
                validate_box(actual, (200, 140))

        self.assertLess(0, selected)
        self.assertLess(selected, 64)
        self.assertFalse(trial_settings(["neck_norm"]).loose_boxes)
        trial = trial_settings(["neck_norm", "loose_boxes"])
        self.assertTrue(trial.loose_boxes)
        self.assertEqual(trial.model_variant, "neck_norm")

    def test_stress_manifest_preserves_split_order_and_clips_at_frame_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "data" / "Kvasir-SEG"
            (dataset / "images").mkdir(parents=True)
            (dataset / "masks").mkdir()
            (root / "splits").mkdir()
            (root / "splits" / "val.txt").write_text("edge.png\ninterior.png\n", encoding="utf-8")
            edge = np.zeros((100, 120), dtype=np.uint8)
            edge[:40, 80:] = 128
            interior = np.zeros_like(edge)
            interior[30:70, 30:90] = 255
            for name, mask in (("edge", edge), ("interior", interior)):
                Image.new("RGB", (120, 100)).save(dataset / "images" / f"{name}.png")
                Image.fromarray(mask).save(dataset / "masks" / f"{name}.png")

            manifest = root / "results" / "val_stress.csv"
            make_stress_prompts(root, manifest)
            original = manifest.read_bytes()
            make_stress_prompts(root, manifest, split="val")
            self.assertEqual(manifest.read_bytes(), original)
            rows = read_prompts(manifest, root)
            self.assertEqual(
                [(row.sample.image_id, row.condition, row.box) for row in rows],
                [
                    ("edge", "loose15", (74, 0, 119, 45)),
                    ("edge", "loose30", (68, 0, 119, 51)),
                    ("interior", "loose15", (21, 24, 98, 75)),
                    ("interior", "loose30", (12, 18, 107, 81)),
                ],
            )
            for row in rows:
                validate_box(row.box, (120, 100))
                self.assertEqual(row.sample.image_path, dataset / "images" / f"{row.sample.image_id}.png")
                self.assertEqual(row.sample.mask_path, dataset / "masks" / f"{row.sample.image_id}.png")


if __name__ == "__main__":
    unittest.main()
