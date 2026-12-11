import unittest
from copy import deepcopy

import numpy as np
import torch
from segment_anything.modeling import (
    ImageEncoderViT,
    MaskDecoder,
    PromptEncoder,
    Sam,
    TwoWayTransformer,
)

from sam_polyp.model import PolypSAM


class TrialModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cls.base = Sam(
                image_encoder=ImageEncoderViT(
                    img_size=64, patch_size=16, embed_dim=64, depth=3, num_heads=4,
                    out_chans=256, window_size=2, global_attn_indexes=(2,),
                ),
                prompt_encoder=PromptEncoder(
                    embed_dim=256, image_embedding_size=(4, 4),
                    input_image_size=(64, 64), mask_in_chans=16,
                ),
                mask_decoder=MaskDecoder(
                    num_multimask_outputs=3, transformer_dim=256,
                    transformer=TwoWayTransformer(
                        depth=2, embedding_dim=256, mlp_dim=128, num_heads=8,
                    ),
                    iou_head_depth=3, iou_head_hidden_dim=32,
                ),
            )
        cls.image = np.random.default_rng(42).integers(0, 256, (31, 53, 3), dtype=np.uint8)
        cls.box = (5, 7, 42, 24)

    def test_neck_norm_adds_only_two_norm_layers_to_e3_trainable_state(self):
        standard = PolypSAM(deepcopy(self.base), "E3", False)
        adapted = PolypSAM(deepcopy(self.base), "E3", False, variant="neck_norm")
        changes = adapted.delta_state_dict()
        new_keys = changes.keys() - standard.delta_state_dict().keys()
        self.assertEqual(new_keys, {
            "sam.image_encoder.neck.1.weight", "sam.image_encoder.neck.1.bias",
            "sam.image_encoder.neck.3.weight", "sam.image_encoder.neck.3.bias",
        })
        self.assertEqual(sum(changes[key].numel() for key in new_keys), 1024)
        prediction = adapted(self.image, self.box)
        torch.testing.assert_close(prediction, standard(self.image, self.box), rtol=0, atol=0)
        prediction.square().mean().backward()
        gradients = dict(adapted.named_parameters())
        self.assertTrue(all(torch.count_nonzero(gradients[key].grad) for key in new_keys))

    def test_hq_fusion_starts_as_e3_and_reloads_after_learning_with_recompute(self):
        standard = PolypSAM(deepcopy(self.base), "E3", False)
        adapted = PolypSAM(deepcopy(self.base), "E3", True, variant="hq_fusion")
        with torch.no_grad():
            torch.testing.assert_close(
                adapted(self.image, self.box), standard(self.image, self.box), rtol=0, atol=0,
            )

        optimizer = torch.optim.SGD((p for p in adapted.parameters() if p.requires_grad), lr=0.1)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            adapted(self.image, self.box).square().mean().backward()
            optimizer.step()

        hq_parameters = dict(adapted.hq_refiner.named_parameters())
        self.assertTrue(all(p.grad is not None and torch.count_nonzero(p.grad) for p in hq_parameters.values()))
        self.assertTrue(all(p.grad is None for p in adapted.parameters() if not p.requires_grad))
        reloaded = PolypSAM(deepcopy(self.base), "E3", False, variant="hq_fusion")
        reloaded.load_delta_state_dict(adapted.delta_state_dict())
        with torch.no_grad():
            result = adapted.eval()(self.image, self.box)
            torch.testing.assert_close(result, reloaded.eval()(self.image, self.box), rtol=0, atol=0)
            self.assertEqual(tuple(result.shape), self.image.shape[:2])

    def test_architecture_variants_are_supported_only_for_e3(self):
        with self.assertRaisesRegex(ValueError, "E3"):
            PolypSAM(deepcopy(self.base), "E2", False, variant="hq_fusion")


if __name__ == "__main__":
    unittest.main()
