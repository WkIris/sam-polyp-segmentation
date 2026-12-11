import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from sam_polyp.data import dice_iou, jitter_box, load_sample, make_prompts, read_prompts, read_split, tight_box


class DataProtocolTest(unittest.TestCase):
    def test_mask_and_boxes_remain_in_original_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data" / "Kvasir-SEG"
            (source / "images").mkdir(parents=True)
            (source / "masks").mkdir()
            (root / "splits").mkdir()
            (root / "splits" / "val.txt").write_text("one.png\n", encoding="utf-8")
            Image.new("RGB", (64, 48)).save(source / "images" / "one.png")
            gray = np.zeros((48, 64), dtype=np.uint8)
            gray[:18, 16:52] = 128
            gray[8, 7] = 127
            Image.fromarray(gray).save(source / "masks" / "one.png")

            sample, = read_split(root, "val")
            image, mask = load_sample(sample)
            self.assertEqual((image.size, image.mode), ((64, 48), "RGB"))
            self.assertEqual(int(mask.sum()), 18 * 36)
            self.assertEqual(tight_box(mask), (16, 0, 51, 17))

            output = root / "val_prompts.csv"
            make_prompts(root, "val", output)
            first = output.read_bytes()
            make_prompts(root, "val", output)
            self.assertEqual(output.read_bytes(), first)
            exact, jitter = read_prompts(output, root)
            self.assertEqual((exact.condition, jitter.condition), ("exact", "jitter"))
            self.assertEqual(exact.sample, sample)
            self.assertEqual(exact.box, tight_box(mask))
            x0, y0, x1, y1 = map(int, jitter.box)
            self.assertTrue(0 <= x0 <= x1 < 64 and 0 <= y0 <= y1 < 48)
            self.assertTrue(mask[y0 : y1 + 1, x0 : x1 + 1].any())
            for actual, original, extent in zip(jitter.box, exact.box, (36, 18, 36, 18)):
                self.assertLessEqual(abs(actual - original), 0.1 * extent)
            self.assertEqual(jitter.box, jitter_box(mask, (16, 0, 51, 17), key="eval:val:one"))

    def test_dice_iou_use_only_foreground_and_original_shape(self):
        truth = np.array([[1, 1, 0], [0, 0, 0]], dtype=bool)
        pred = np.array([[1, 0, 1], [0, 0, 0]], dtype=bool)
        self.assertEqual(dice_iou(pred, truth), (0.5, 1 / 3))
        self.assertEqual(dice_iou(truth, truth), (1, 1))
        self.assertEqual(dice_iou(np.zeros_like(truth), truth), (0, 0))
        with self.assertRaises(ValueError):
            dice_iou(pred.T, truth)


if __name__ == "__main__":
    unittest.main()
