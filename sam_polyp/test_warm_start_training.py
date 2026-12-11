from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sam_polyp import train


class TinyPolypModel(torch.nn.Module):
    experiment = "E3"
    variant = "neck_norm"

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.encode_calls = 0
        self.decoded = None

    def encode(self, image):
        self.encode_calls += 1
        return self.weight

    def decode_passes(self, embedding, original_size, box, *, passes):
        self.decoded = original_size, box, passes
        return embedding.expand(original_size), (embedding * 2 + 1).expand(original_size)

    @torch.no_grad()
    def load_delta_state_dict(self, state):
        self.weight.copy_(state["weight"])


class WarmStartTrainingTest(unittest.TestCase):
    def test_init_weights_loads_only_delta_and_rejects_incompatible_metadata(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "starting.pt"
            record = {
                "sam_revision": train.SAM_REVISION,
                "base_sha256": "team_base",
                "experiment": "E3",
                "variant": "neck_norm",
                "config": {"seed": 42},
                "delta": {"weight": torch.tensor(3.0)},
            }
            torch.save(record, path)
            model = TinyPolypModel()
            train.load_initial_weights(path, model, base_hash="team_base", seed=42)
            self.assertEqual(model.weight.item(), 3.0)

            for key, value in (
                ("sam_revision", "other"), ("base_sha256", "other"), ("experiment", "E2"),
                ("variant", "standard"), ("config", {"seed": 7}),
            ):
                torch.save(dict(record, **{key: value}), path)
                model = TinyPolypModel()
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Initial checkpoint"):
                    train.load_initial_weights(path, model, base_hash="team_base", seed=42)
                self.assertEqual(model.weight.item(), 0.0)

    def test_two_pass_loss_encodes_once_and_averages_both_dense_losses(self):
        model = TinyPolypModel()
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        truth = np.array([[True, False, True], [True, False, False]])
        box = (0, 0, 2, 1)
        first_loss = train.segmentation_loss(model.weight.expand(truth.shape), truth)
        second_loss = train.segmentation_loss((2 * model.weight + 1).expand(truth.shape), truth)
        expected = (first_loss + second_loss) / 2
        actual = train.sample_loss(model, None, None, image, truth, box, mask_passes=2)

        self.assertEqual(model.encode_calls, 1)
        self.assertEqual(model.decoded, (truth.shape, box, 2))
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, model.weight)[0], torch.autograd.grad(expected, model.weight)[0],
        )

    def test_cli_defaults_and_explicit_continuation_args(self):
        command = [
            "train", "--experiment", "E3", "--data-root", "data", "--val-prompts", "prompts.csv",
            "--base", "sam.pth", "--run", "out", "--trial", "neck_norm",
        ]
        with patch.object(train, "train") as dispatch:
            with patch("sys.argv", command):
                train.main()
            legacy = dispatch.call_args.args[0]
            self.assertEqual((legacy.init_weights, legacy.learning_rate, legacy.mask_passes), (None, 1e-4, 1))
            with patch("sys.argv", command + [
                "--init-weights", "start.pt", "--learning-rate", "1e-5", "--mask-passes", "2",
            ]):
                train.main()
            continuation = dispatch.call_args.args[0]
            self.assertEqual(
                (continuation.init_weights, continuation.learning_rate, continuation.mask_passes),
                (Path("start.pt"), 1e-5, 2),
            )


if __name__ == "__main__":
    unittest.main()
