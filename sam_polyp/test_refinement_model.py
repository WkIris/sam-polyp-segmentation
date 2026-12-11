from copy import deepcopy
import unittest

import numpy as np
from segment_anything import SamPredictor
import torch

from sam_polyp import test_trial_model
from sam_polyp.model import PolypSAM


class RefinementModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = test_trial_model.TrialModelTest
        fixture.setUpClass()
        cls.addClassCleanup(fixture.doClassCleanups)
        cls.base = fixture.base

    def test_both_passes_match_the_official_predictor_on_nonsquare_images(self):
        model = PolypSAM(deepcopy(self.base), "E0", False).eval()
        official = SamPredictor(model.sam)
        rng = np.random.default_rng(42)
        for height, width in ((53, 31), (31, 53)):
            with self.subTest(height=height, width=width), torch.no_grad():
                image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
                box = (5, 7, width - 4, height - 3)
                official.set_image(image)
                expected_first, _, raw = official.predict(
                    box=np.asarray(box), multimask_output=False, return_logits=True,
                )
                expected_second, _, _ = official.predict(
                    box=np.asarray(box), mask_input=raw, multimask_output=False, return_logits=True,
                )

                embedding = model.encode(image)
                steps = []
                first, second = model.decode_passes(embedding, (height, width), box, 2,
                                                   on_pass_complete=steps.append)
                self.assertEqual(steps, [1, 2])
                torch.testing.assert_close(first, torch.from_numpy(expected_first[0]), rtol=0, atol=0)
                torch.testing.assert_close(second, torch.from_numpy(expected_second[0]), rtol=0, atol=0)
                torch.testing.assert_close(first, model.decode(embedding, (height, width), box), rtol=0, atol=0)

    def test_second_pass_uses_raw_mask_logits_without_backpropagating_through_the_prompt(self):
        model = PolypSAM(deepcopy(self.base), "E3", False)
        image = np.random.default_rng(2).integers(0, 256, (31, 53, 3), dtype=np.uint8)
        provided_masks = []
        raw_predictions = []

        def record_mask(_module, _args, kwargs):
            provided_masks.append(kwargs["masks"])

        with (
            model.sam.prompt_encoder.register_forward_pre_hook(record_mask, with_kwargs=True),
            model.sam.mask_decoder.register_forward_hook(lambda _module, _args, output: raw_predictions.append(output[0])),
        ):
            first, second = model.decode_passes(model.encode(image), image.shape[:2], (7, 6, 41, 20), 2)

        self.assertIsNone(provided_masks[0])
        feedback = provided_masks[1]
        self.assertEqual(feedback.shape, (1, 1, *model.sam.prompt_encoder.mask_input_size))
        self.assertFalse(feedback.requires_grad)
        self.assertEqual(feedback.dtype, torch.float32)
        self.assertTrue(raw_predictions[0].requires_grad)
        torch.testing.assert_close(feedback, raw_predictions[0], rtol=0, atol=0)
        self.assertTrue(first.requires_grad and second.requires_grad)
        second.square().mean().backward()
        self.assertTrue(any(p.grad is not None and torch.count_nonzero(p.grad)
                            for p in model.sam.mask_decoder.parameters()))


if __name__ == "__main__":
    unittest.main()
