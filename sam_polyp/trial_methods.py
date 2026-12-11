"""Training-only variants for the matched SAM ViT-B trials."""

from collections.abc import Sequence
import hashlib
import math
import random

import numpy as np
from PIL import Image, ImageCms
import torch
from torch import Tensor
from torch.nn.functional import binary_cross_entropy_with_logits

from sam_polyp.data import Box, Sample, load_sample, tight_box


def _trial_seed(stream: str, seed: int, epoch: int, image_id: str) -> int:
    key = f"sam-polyp:{stream}:{seed}:{epoch}:{image_id}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


class TrialAugmentation:
    """Move each image halfway toward another training image's LAB statistics."""

    def __init__(self, samples: Sequence[Sample], seed: int):
        self.seed = seed
        self.sample_index = {sample.image_id: index for index, sample in enumerate(samples)}
        srgb = ImageCms.createProfile("sRGB")
        lab = ImageCms.createProfile("LAB")
        self.to_lab = ImageCms.buildTransform(srgb, lab, "RGB", "LAB")
        self.to_rgb = ImageCms.buildTransform(lab, srgb, "LAB", "RGB")
        self.statistics = []
        for sample in samples:
            with Image.open(sample.image_path) as image:
                lab_pixels = self._lab_pixels(image.convert("RGB"))
            mean = lab_pixels.mean(axis=(0, 1), dtype=np.float64)
            std = lab_pixels.std(axis=(0, 1), dtype=np.float64)
            self.statistics.append((mean, std))

    def _lab_pixels(self, image: Image.Image) -> np.ndarray:
        lab_image = ImageCms.applyTransform(image, self.to_lab)
        packed = np.asarray(lab_image)
        pixels = packed.astype(np.float32)
        # Pillow packs the signed a and b coordinates into unsigned bytes.
        pixels[..., 1:] = packed[..., 1:].view(np.int8)
        return pixels

    def __call__(self, image: Image.Image, sample: Sample, epoch: int) -> Image.Image:
        rng = random.Random(_trial_seed("lab_color", self.seed, epoch, sample.image_id))
        if len(self.statistics) < 2 or rng.random() >= 0.5:
            return image

        source_index = self.sample_index[sample.image_id]
        donor_index = rng.randrange(len(self.statistics) - 1)
        if donor_index >= source_index:
            donor_index += 1
        source_mean, source_std = self.statistics[source_index]
        donor_mean, donor_std = self.statistics[donor_index]
        source_pixels = self._lab_pixels(image)
        matched = (source_pixels - source_mean) * (donor_std / np.maximum(source_std, 1e-6)) + donor_mean
        halfway = (0.5 * source_pixels + 0.5 * matched).round()
        packed = np.empty(halfway.shape, dtype=np.uint8)
        packed[..., 0] = halfway[..., 0].clip(0, 255).astype(np.uint8)
        packed[..., 1:] = halfway[..., 1:].clip(-128, 127).astype(np.int8).view(np.uint8)
        lab_image = Image.frombytes("LAB", image.size, packed.tobytes())
        return ImageCms.applyTransform(lab_image, self.to_rgb)


class LowFillLossWeights:
    """Precompute unit-mean whole-image loss weights for a fixed training split."""

    def __init__(self, samples: Sequence[Sample]):
        if not samples:
            raise ValueError("Low-fill loss weights require training samples")

        multipliers = {}
        for sample in samples:
            if sample.image_id in multipliers:
                raise ValueError(f"Duplicate training image ID: {sample.image_id}")
            _, mask = load_sample(sample)
            x0, y0, x1, y1 = tight_box(mask)
            box_area = (x1 - x0 + 1) * (y1 - y0 + 1)
            foreground_area = int(mask.sum())
            multipliers[sample.image_id] = 1.5 if 5 * foreground_area < 3 * box_area else 1.0

        self.low_count = sum(multiplier > 1.0 for multiplier in multipliers.values())
        self.sample_count = len(multipliers)
        self.normalizer = sum(multipliers.values()) / self.sample_count
        self._weights = {image_id: multiplier / self.normalizer for image_id, multiplier in multipliers.items()}

    def __getitem__(self, image_id: str) -> float:
        return self._weights[image_id]


def _hard_background_bce(logits: Tensor, target: Tensor, box: Box) -> Tensor:
    height, width = target.shape
    x0, y0, x1, y1 = box
    left = max(0, min(width, math.ceil(x0)))
    top = max(0, min(height, math.ceil(y0)))
    right = max(0, min(width, math.floor(x1) + 1))
    bottom = max(0, min(height, math.floor(y1) + 1))
    region = (slice(top, bottom), slice(left, right))

    per_pixel = binary_cross_entropy_with_logits(logits, target, reduction="none")
    background = target[region] == 0
    weight = logits[region].detach().sigmoid().square() * background
    penalty = (weight * per_pixel[region]).sum() / background.sum().clamp_min(1)
    return per_pixel.mean() + 0.2 * penalty


def _uncertain_points_bce(logits: Tensor, target: Tensor, seed: int, epoch: int, image_id: str) -> Tensor:
    generator = torch.Generator().manual_seed(_trial_seed("point_bce", seed, epoch, image_id))
    flat_logits = logits.reshape(-1)
    flat_target = target.reshape(-1)
    draws = torch.randint(flat_logits.numel(), (12288 + 1024,), generator=generator, device="cpu")
    candidates = draws[:12288].to(logits.device)
    uniform = draws[12288:].to(logits.device)
    uncertainty = flat_logits.detach()[candidates].abs()
    order = torch.argsort(uncertainty, stable=True)
    selected = torch.cat((candidates[order[:3072]], uniform))
    return binary_cross_entropy_with_logits(flat_logits[selected], flat_target[selected])


def trial_bce(
    logits: Tensor, target: Tensor, box: Box, mode: str, *, seed: int, epoch: int, image_id: str,
) -> Tensor:
    """Return the experiment's BCE component, leaving Dice to the shared trainer."""
    logits = logits.float()
    target = torch.as_tensor(target, device=logits.device, dtype=torch.float32)
    if mode == "hard_background":
        return _hard_background_bce(logits, target, box)
    if mode == "uncertain_points":
        return _uncertain_points_bce(logits, target, seed, epoch, image_id)
    raise ValueError(f"Unknown trial BCE mode: {mode}")


def cosine_learning_rate(step: int, total_steps: int) -> float:
    """Decay from 1e-4 to 1e-5 over zero-based optimizer update indices."""
    if not 0 <= step < total_steps:
        raise ValueError(f"Update {step} falls outside the {total_steps} scheduled updates")
    if total_steps == 1:
        return 1e-4
    fraction = step / (total_steps - 1)
    return 1e-5 + 0.5 * (1e-4 - 1e-5) * (1 + math.cos(math.pi * fraction))
