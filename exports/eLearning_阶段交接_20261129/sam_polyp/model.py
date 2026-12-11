"""Box-prompted SAM ViT-B training and shared checkpoint loading."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


class LoRAQKV(nn.Module):
    """Add low-rank updates to query and value in SAM's fused projection."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: int = 4):
        super().__init__()
        width = base.in_features
        if base.out_features != 3 * width:
            raise ValueError("Expected a fused QKV projection with output width 3×input width")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.q_down = nn.Linear(width, rank, bias=False)
        self.q_up = nn.Linear(rank, width, bias=False)
        self.v_down = nn.Linear(width, rank, bias=False)
        self.v_up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.q_up.weight)
        nn.init.zeros_(self.v_up.weight)

    def forward(self, features: Tensor) -> Tensor:
        query, key, value = self.base(features).chunk(3, dim=-1)
        query = query + self.q_up(self.q_down(features)) * self.scale
        value = value + self.v_up(self.v_down(features)) * self.scale
        return torch.cat((query, key, value), dim=-1)


class PolypSAM(nn.Module):
    """One RGB image and one original-pixel XYXY box produce H×W logits."""

    def __init__(self, sam: nn.Module, experiment: str, activation_checkpointing: bool):
        super().__init__()
        from segment_anything.utils.transforms import ResizeLongestSide

        self.sam = sam.requires_grad_(False)
        self.experiment = experiment
        self.activation_checkpointing = activation_checkpointing
        self.resize = ResizeLongestSide(sam.image_encoder.img_size)
        if experiment != "E0":
            self.sam.mask_decoder.requires_grad_(True)
        if experiment == "E3":
            for block in self.sam.image_encoder.blocks:
                block.attn.qkv = LoRAQKV(block.attn.qkv, rank=4, alpha=4)

    def encode(self, image: np.ndarray) -> Tensor:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected an H×W×3 uint8 RGB image")
        resized = np.array(self.resize.apply_image(image), copy=True)
        pixels = torch.from_numpy(resized).permute(2, 0, 1).contiguous().to(self.sam.device)
        pixels = self.sam.preprocess(pixels).unsqueeze(0)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.experiment == "E3"):
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                return self._encode_with_checkpointing(pixels)
            return self.sam.image_encoder(pixels)

    def _encode_with_checkpointing(self, pixels: Tensor) -> Tensor:
        # Follow the pinned SAM image encoder forward pass, checkpointing each block.
        encoder = self.sam.image_encoder
        features = encoder.patch_embed(pixels)
        if encoder.pos_embed is not None:
            features = features + encoder.pos_embed
        for block in encoder.blocks:
            features = checkpoint(block, features, use_reentrant=False)
        return encoder.neck(features.permute(0, 3, 1, 2))

    def decode(
        self, embedding: Tensor, original_size: tuple[int, int], box: Sequence[float]
    ) -> Tensor:
        scaled_box = self.resize.apply_boxes(np.asarray(box), original_size)
        coordinates = torch.as_tensor(scaled_box, device=self.sam.device, dtype=torch.float32)
        prompt_encoder = self.sam.prompt_encoder
        with torch.no_grad():
            sparse, dense = prompt_encoder(points=None, boxes=coordinates, masks=None)
            positions = prompt_encoder.get_dense_pe()
        low_res, _ = self.sam.mask_decoder(
            image_embeddings=embedding.to(self.sam.device),
            image_pe=positions,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        input_size = self.resize.get_preprocess_shape(*original_size, self.resize.target_length)
        return self.sam.postprocess_masks(low_res.float(), input_size, original_size)[0, 0]

    def forward(self, image: np.ndarray, box: Sequence[float]) -> Tensor:
        return self.decode(self.encode(image), image.shape[:2], box)

    def delta_state_dict(self) -> dict[str, Tensor]:
        """Export only trainable parameter tensors, with stable names and CPU storage."""
        return {
            name: parameter.detach().to(device="cpu", copy=True)
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def load_delta_state_dict(self, state: Mapping[str, Tensor]) -> None:
        expected = {name: value for name, value in self.named_parameters() if value.requires_grad}
        missing = sorted(expected.keys() - state.keys())
        extra = sorted(state.keys() - expected.keys())
        if missing or extra:
            raise ValueError(f"Incompatible {self.experiment} delta: missing={missing}, extra={extra}")
        for name, value in state.items():
            parameter = expected[name]
            if not isinstance(value, Tensor) or value.shape != parameter.shape or value.dtype != parameter.dtype:
                raise ValueError(f"Incompatible tensor in model delta: {name}")
        for name, value in state.items():
            expected[name].copy_(value)


def build_model(
    base_checkpoint: str | Path,
    experiment: str,
    device: str | torch.device,
    *,
    activation_checkpointing: bool = False,
) -> PolypSAM:
    if experiment not in {"E0", "E1", "E2", "E3"}:
        raise ValueError(f"Unknown experiment: {experiment}")
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"]()
    state = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    sam.load_state_dict(state, strict=True)
    return PolypSAM(sam, experiment, activation_checkpointing).to(device).eval()
