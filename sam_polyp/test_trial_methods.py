from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageCms
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from sam_polyp.data import Sample
from sam_polyp.trial_methods import TrialAugmentation, cosine_learning_rate, trial_bce


class TrialMethodsTest(unittest.TestCase):
    def test_cosine_hits_both_endpoints_and_has_the_expected_midpoint(self):
        self.assertAlmostEqual(cosine_learning_rate(0, 3500), 1e-4)
        self.assertAlmostEqual(cosine_learning_rate(3499, 3500), 1e-5)
        self.assertAlmostEqual(cosine_learning_rate(1, 3), 5.5e-5)
        self.assertAlmostEqual(cosine_learning_rate(0, 1), 1e-4)

    def test_color_augmentation_is_repeatable_and_never_chooses_the_anchor_as_donor(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            anchor = Sample("anchor", None, folder / "anchor.png", folder / "mask.png")
            donor = Sample("donor", None, folder / "donor.png", folder / "mask.png")
            image = Image.new("RGB", (23, 13), (174, 61, 80))
            image.save(anchor.image_path)
            Image.new("RGB", (23, 13), (76, 168, 133)).save(donor.image_path)

            augmentation = TrialAugmentation([anchor, donor], seed=42)
            epochs = range(1, 25)
            augmented = [augmentation(image, anchor, epoch) for epoch in epochs]
            for epoch, result in zip(epochs, augmented):
                self.assertEqual(result.size, image.size)
                self.assertEqual(result.mode, "RGB")
                self.assertEqual(augmentation(image, anchor, epoch).tobytes(), result.tobytes())
            changed = [result for result in augmented if result is not image]
            self.assertGreater(len(changed), 0)
            self.assertLess(len(changed), len(augmented))
            self.assertTrue(all(result.tobytes() != image.tobytes() for result in changed))
            self.assertEqual(image.getpixel((0, 0)), (174, 61, 80))

    def test_color_transfer_moves_across_signed_lab_chroma_without_wraparound(self):
        profile = ImageCms.buildTransform(
            ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB"), "RGB", "LAB",
        )

        def lab_at_origin(image):
            lightness, a, b = ImageCms.applyTransform(image, profile).getpixel((0, 0))
            return lightness, a - 128, b - 128

        with TemporaryDirectory() as folder:
            folder = Path(folder)
            anchor = Sample("anchor", None, folder / "anchor.png", folder / "mask.png")
            donor = Sample("donor", None, folder / "donor.png", folder / "mask.png")
            anchor_image = Image.new("RGB", (8, 8), (174, 61, 80))
            donor_image = Image.new("RGB", (8, 8), (76, 168, 133))
            anchor_image.save(anchor.image_path)
            donor_image.save(donor.image_path)
            augmentation = TrialAugmentation([anchor, donor], seed=42)
            output = next(
                image for image in (augmentation(anchor_image, anchor, epoch) for epoch in range(1, 25))
                if image is not anchor_image
            )
            source_lab, donor_lab = lab_at_origin(anchor_image), lab_at_origin(donor_image)
            for value, source, other in zip(lab_at_origin(output), source_lab, donor_lab):
                self.assertLess(abs(value - (source + other) / 2), 2)

    def test_hard_background_weights_only_in_box_background_and_detaches_weights(self):
        logits = torch.tensor([[-2.0, 0.0, 1.0], [2.0, -3.0, 3.0]], requires_grad=True)
        target = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        dense = binary_cross_entropy_with_logits(logits, target)
        probability = logits.detach().sigmoid()
        eligible = torch.tensor([[False, True, False], [False, False, True]])
        penalty = (probability[eligible].square() * torch.nn.functional.softplus(logits[eligible])).mean()
        expected = dense + 0.2 * penalty
        actual = trial_bce(logits, target, (1, 0, 2, 1), "hard_background", seed=1, epoch=1, image_id="image")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0],
        )

    def test_hard_background_with_no_eligible_pixels_remains_dense_bce(self):
        logits = torch.zeros((3, 3), dtype=torch.bfloat16, requires_grad=True)
        target = torch.ones((3, 3))
        actual = trial_bce(logits, target, (0, 0, 2, 2), "hard_background", seed=2, epoch=4, image_id="image")
        torch.testing.assert_close(actual, binary_cross_entropy_with_logits(logits.float(), target))
        self.assertTrue(torch.isfinite(torch.autograd.grad(actual, logits)[0]).all())

    def test_point_bce_draws_4096_positions_and_backpropagates_to_uncertain_pixels(self):
        logits = torch.zeros((128, 128))
        logits[:, 64:] = 8
        logits.requires_grad_()
        target = torch.zeros_like(logits)
        inputs = dict(seed=42, epoch=6, image_id="image")
        first = trial_bce(logits, target, (0, 0, 127, 127), "uncertain_points", **inputs)
        repeated = trial_bce(logits, target, (0, 0, 127, 127), "uncertain_points", **inputs)
        torch.testing.assert_close(first, repeated)
        gradient, = torch.autograd.grad(first, logits)

        draws = gradient / logits.detach().sigmoid() * 4096
        self.assertEqual(round(draws.sum().item()), 4096)
        self.assertGreaterEqual(round(draws[:, :64].sum().item()), 3072)
        self.assertGreater(torch.count_nonzero(draws[:, 64:]).item(), 0)
        self.assertLessEqual(torch.count_nonzero(gradient).item(), 4096)


if __name__ == "__main__":
    unittest.main()
