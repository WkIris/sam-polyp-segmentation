import unittest

import torch

from sam_polyp.train import segmentation_loss


class BoundaryLossTest(unittest.TestCase):
    def test_background_gradient_is_larger_near_mask_boundary(self):
        truth = torch.zeros((80, 176), dtype=torch.bool)
        truth[:, 88:] = True
        logits = torch.zeros(truth.shape, dtype=torch.bfloat16, requires_grad=True)

        default = segmentation_loss(logits, truth)
        default_gradient, = torch.autograd.grad(default, logits)
        boundary = segmentation_loss(logits, truth, loss="boundary_bce")
        boundary_gradient, = torch.autograd.grad(boundary, logits)

        self.assertEqual(boundary.dtype, torch.float32)
        self.assertTrue(torch.isfinite(boundary_gradient).all())
        self.assertEqual(default_gradient[40, 87], default_gradient[40, 20])
        self.assertGreater(boundary_gradient[40, 87], boundary_gradient[40, 20])

    def test_solid_foreground_has_no_extra_weight_at_image_border(self):
        truth = torch.ones((4, 10), dtype=torch.bool)
        logits = torch.linspace(-2, 2, 40).reshape(truth.shape)
        expected = segmentation_loss(logits, truth)
        actual = segmentation_loss(logits, truth, loss="boundary_bce")
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
