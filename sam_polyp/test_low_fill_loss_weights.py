from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from sam_polyp.data import Sample
from sam_polyp.trial_methods import LowFillLossWeights


class LowFillLossWeightsTest(unittest.TestCase):
    def test_normalized_weight_uses_inclusive_box_and_strict_sixty_percent_cutoff(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            samples = []
            for name, foreground in (
                ("low", (0, 4)), ("equal", (0, 2, 4)), ("single_pixel", (2,)),
            ):
                # Gray 128 belongs to the foreground. Gray 127 does not.
                image_path = folder / f"{name}_image.png"
                mask_path = folder / f"{name}_mask.png"
                Image.new("RGB", (5, 1)).save(image_path)
                mask = Image.new("L", (5, 1), 127)
                for col in foreground:
                    mask.putpixel((col, 0), 128)
                mask.save(mask_path)
                samples.append(Sample(name, None, image_path, mask_path))

            weights = LowFillLossWeights(samples)

        self.assertEqual(weights.sample_count, 3)
        self.assertEqual(weights.low_count, 1)
        self.assertAlmostEqual(weights.normalizer, 3.5 / 3)
        self.assertAlmostEqual(weights["low"], 1.5 / weights.normalizer)
        self.assertAlmostEqual(weights["equal"], 1.0 / weights.normalizer)
        self.assertAlmostEqual(weights["equal"], weights["single_pixel"])
        self.assertAlmostEqual(sum(weights[sample.image_id] for sample in samples), len(samples))
        with self.assertRaises(KeyError):
            weights["unseen_held_out"]

    def test_cannot_build_weights_without_training_rows(self):
        with self.assertRaises(ValueError):
            LowFillLossWeights([])


if __name__ == "__main__":
    unittest.main()
