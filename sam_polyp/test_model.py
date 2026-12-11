import unittest

import torch
from torch import nn

from sam_polyp.model import LoRAQKV


class LoRAQKVTest(unittest.TestCase):
    def test_starts_at_base_and_training_changes_only_query_and_value(self):
        torch.manual_seed(42)
        base = nn.Linear(6, 18)
        features = torch.randn(2, 3, 6)
        reference = base(features).detach()
        adapter = LoRAQKV(base, rank=4, alpha=4)
        torch.testing.assert_close(adapter(features), reference, rtol=0, atol=0)

        optimizer = torch.optim.SGD(
            (parameter for parameter in adapter.parameters() if parameter.requires_grad),
            lr=0.05,
        )
        for _ in range(2):
            optimizer.zero_grad()
            adapter(features).square().mean().backward()
            optimizer.step()

        prediction = adapter(features).detach()
        torch.testing.assert_close(prediction[..., 6:12], reference[..., 6:12], rtol=0, atol=0)
        self.assertFalse(torch.equal(prediction[..., :6], reference[..., :6]))
        self.assertFalse(torch.equal(prediction[..., 12:], reference[..., 12:]))
        self.assertIsNone(base.weight.grad)
        self.assertIsNone(base.bias.grad)


if __name__ == "__main__":
    unittest.main()
