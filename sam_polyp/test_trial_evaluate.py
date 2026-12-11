import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from sam_polyp.data import Prompt, Sample
from sam_polyp.evaluate import SAM_REVISION, evaluate_rows, load_for_inference


class TrialEvaluationTest(unittest.TestCase):
    def test_variant_checkpoint_loads_its_architecture(self):
        record = {
            "sam_revision": SAM_REVISION, "base_sha256": "digest", "experiment": "E3",
            "delta": {"example": torch.tensor(42)}, "variant": "hq_fusion",
        }
        with patch("sam_polyp.evaluate.torch.load", return_value=record), \
             patch("sam_polyp.evaluate.file_hash", return_value="digest"), \
             patch("sam_polyp.evaluate.build_model") as build:
            load_for_inference(Path("base"), Path("weights"), "cpu")
            build.assert_called_once_with(Path("base"), "E3", "cpu", variant="hq_fusion")
            build.return_value.load_delta_state_dict.assert_called_once_with(record["delta"])
            build.reset_mock()
            del record["variant"]
            load_for_inference(Path("base"), Path("weights"), "cpu")
            build.assert_called_once_with(Path("base"), "E3", "cpu", variant="standard")

    def test_opt_in_saves_binary_mask_and_error_counts(self):
        class FixedModel:
            def eval(self):
                return self

            def encode(self, pixels):
                return None

            def decode(self, embedding, shape, box):
                return torch.tensor([[2, -2], [2, -2]])

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            image_path, mask_path = root / "image.png", root / "truth.png"
            Image.new("RGB", (2, 2)).save(image_path)
            Image.fromarray(np.array([[255, 255], [0, 0]], dtype=np.uint8)).save(mask_path)
            sample = Sample("one", None, image_path, mask_path)
            prompts = [Prompt(sample, "exact", (0, 0, 1, 0))]
            common = dict(device=torch.device("cpu"), precision="fp32")
            regular = evaluate_rows(FixedModel(), prompts, output=root / "regular", **common)
            scored = evaluate_rows(FixedModel(), prompts, output=root / "scored", save_masks=True, **common)
            self.assertEqual(scored, regular)
            self.assertFalse((root / "regular" / "masks").exists())
            with (root / "regular" / "metrics.csv").open(newline="") as handle:
                saved = next(csv.DictReader(handle))
            self.assertFalse({"fp_pixels", "fn_pixels", "mask_path"} & saved.keys())
            with (root / "scored" / "metrics.csv").open(newline="") as handle:
                saved = next(csv.DictReader(handle))
            self.assertEqual((saved["fp_pixels"], saved["fn_pixels"]), ("1", "1"))
            with Image.open(root / "scored" / saved["mask_path"]) as prediction:
                self.assertEqual(prediction.format, "PNG")
                np.testing.assert_array_equal(np.asarray(prediction), [[255, 0], [255, 0]])


if __name__ == "__main__":
    unittest.main()
