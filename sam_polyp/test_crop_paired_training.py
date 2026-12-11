import unittest
from unittest.mock import patch

import numpy as np
import torch

from sam_polyp.data import tight_box, training_crop
from sam_polyp.train import box_background_consistency, paired_box_loss, segmentation_loss, trial_settings


class TrainingCropTest(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(48 * 80 * 3, dtype=np.int32).astype(np.uint8).reshape(48, 80, 3)
        self.truth = np.zeros((48, 80), dtype=bool)
        self.truth[38:48, 2:24] = True
        self.prompt = (4, 39, 31, 46)

    def test_crop_matches_image_and_mask_and_keeps_cutoff_target_intact(self):
        for sample_index in range(50):
            cropped, mask, prompt = training_crop(
                self.image, self.truth, self.prompt, seed=42, epoch=1, image_id=str(sample_index),
            )
            if cropped.shape == self.image.shape:
                continue
            x0, y0, x1, y1 = prompt
            dx, dy = self.prompt[0] - x0, self.prompt[1] - y0
            height, width = mask.shape
            np.testing.assert_array_equal(cropped, self.image[dy:dy + height, dx:dx + width])
            np.testing.assert_array_equal(mask, self.truth[dy:dy + height, dx:dx + width])
            self.assertEqual(prompt, (self.prompt[0] - dx, self.prompt[1] - dy,
                                      self.prompt[2] - dx, self.prompt[3] - dy))
            self.assertTrue(0 <= x0 <= x1 < width and 0 <= y0 <= y1 < height)
            self.assertEqual(mask.sum(), self.truth.sum())
            self.assertEqual(tight_box(mask)[3], height - 1)
            return
        self.fail("The fitting edge case must produce at least one real crop")

    def test_deterministic_and_full_frame_fallback(self):
        all_foreground = np.ones_like(self.truth)
        for index in range(10):
            key = dict(seed=42, epoch=2, image_id=str(index))
            first = training_crop(self.image, self.truth, self.prompt, **key)
            second = training_crop(self.image, self.truth, self.prompt, **key)
            self.assertEqual(first[2], second[2])
            np.testing.assert_array_equal(first[0], second[0])
            np.testing.assert_array_equal(first[1], second[1])
            fallback = training_crop(self.image, all_foreground, self.prompt, **key)
            self.assertIs(fallback[0], self.image)
            self.assertIs(fallback[1], all_foreground)
            self.assertEqual(fallback[2], self.prompt)


class PairedTrainingTest(unittest.TestCase):
    def test_consistency_only_charges_more_foreground_on_background_inside_wide(self):
        exact = torch.zeros((3, 4), requires_grad=True)
        wide = torch.tensor([[3., 0., 3., 3.], [3., 2., -2., 3.], [3., 0., 1., 3.]], requires_grad=True)
        truth = np.zeros((3, 4), dtype=bool)
        truth[0, 2] = True
        term = box_background_consistency(exact, wide, truth, (1, 0, 2, 2))
        expected = ((wide[1, 1].sigmoid() - 0.5).square() + (wide[2, 2].sigmoid() - 0.5).square()) / 5
        torch.testing.assert_close(term, expected)
        term.backward()
        self.assertIsNone(exact.grad)
        actual = torch.nonzero(wide.grad).tolist()
        self.assertEqual(actual, [[1, 1], [2, 2]])

    def test_empty_background_yields_finite_zero_and_no_gradient(self):
        exact = torch.zeros((2, 2), requires_grad=True)
        wide = torch.ones_like(exact, requires_grad=True)
        truth = np.ones((2, 2), dtype=bool)
        term = box_background_consistency(exact, wide, truth, (0, 0, 1, 1))
        self.assertEqual(term.detach().item(), 0.0)
        term.backward()
        self.assertIsNone(exact.grad)
        torch.testing.assert_close(wide.grad, torch.zeros_like(wide))

    def test_two_decodes_share_one_encoding_and_control_matches_dense_loss(self):
        image = np.zeros((2, 2, 3), dtype=np.uint8)
        truth = np.array([[False, True], [False, False]])
        exact = (1, 0, 1, 0)
        wide = (0, 0, 1, 1)
        logits = (torch.zeros((2, 2), requires_grad=True), torch.ones((2, 2), requires_grad=True))

        class Model:
            def encode(self, pixels):
                return pixels

            def decode(self, embedding, shape, box):
                return logits[0] if box == exact else logits[1]

        model = Model()
        with patch.object(model, "encode", wraps=model.encode) as encode, patch.object(
            model, "decode", wraps=model.decode,
        ) as decode:
            control = paired_box_loss(model, image, truth, exact, wide, consistency_weight=0.0)
        self.assertEqual(encode.call_count, 1)
        self.assertEqual([call.args[2] for call in decode.call_args_list], [exact, wide])
        expected = 0.5 * (segmentation_loss(logits[0], truth) + segmentation_loss(logits[1], truth))
        torch.testing.assert_close(control, expected)
        regularized = paired_box_loss(model, image, truth, exact, wide, consistency_weight=0.25)
        torch.testing.assert_close(regularized, expected + 0.25 * (logits[1][0, 0].sigmoid() - 0.5).square())

    def test_interventions_allow_neck_norm_only_as_a_companion(self):
        for strategy in ("train_crop", "paired_boxes", "paired_background"):
            self.assertEqual(trial_settings(["neck_norm", strategy]).training_intervention, strategy)
            for other in ("loose_boxes", "cosine", "hq_fusion", "paired_boxes" if strategy == "train_crop" else "train_crop"):
                with self.subTest(strategy=strategy, other=other), self.assertRaises(ValueError):
                    trial_settings([strategy, other])


if __name__ == "__main__":
    unittest.main()
