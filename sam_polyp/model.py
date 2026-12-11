"""Box-prompted SAM ViT-B training and shared checkpoint loading."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import interpolate
from torch.utils.checkpoint import checkpoint


MODEL_VARIANTS = ("standard", "neck_norm", "hq_fusion")
FIRST_GLOBAL_VIT_B_BLOCK = 2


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


@dataclass(frozen=True)
class HQEmbedding:
    early: Tensor
    late: Tensor


class HQFusion(nn.Module):
    """Refine the original mask logits using early and late encoder features."""

    def __init__(self, early_channels: int, late_channels: int):
        super().__init__()
        self.early_projection = nn.Conv2d(early_channels, 16, kernel_size=1)
        self.late_projection = nn.Conv2d(late_channels, 16, kernel_size=1)
        self.refine = nn.Sequential(
            nn.Conv2d(33, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, kernel_size=1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, embedding: HQEmbedding, low_res: Tensor) -> Tensor:
        early = self.early_projection(embedding.early.to(low_res.device))
        late = self.late_projection(embedding.late.to(low_res.device))
        details = interpolate(
            torch.cat((early, late), dim=1), size=low_res.shape[-2:],
            mode="bilinear", align_corners=False,
        )
        return low_res + self.refine(torch.cat((details, low_res), dim=1))


class PolypSAM(nn.Module):
    """One RGB image and one original-pixel XYXY box produce H×W logits."""

    def __init__(
        self, sam: nn.Module, experiment: str, activation_checkpointing: bool,
        *, variant: str = "standard",
    ):
        super().__init__()
        from segment_anything.utils.transforms import ResizeLongestSide

        if variant not in MODEL_VARIANTS:
            raise ValueError(f"Unknown model variant: {variant}")
        if variant != "standard" and experiment != "E3":
            raise ValueError("Architecture variants require experiment E3")
        self.sam = sam.requires_grad_(False)
        self.experiment = experiment
        self.variant = variant
        self.activation_checkpointing = activation_checkpointing
        self.hq_refiner = None
        self.resize = ResizeLongestSide(sam.image_encoder.img_size)
        if experiment != "E0":
            self.sam.mask_decoder.requires_grad_(True)
        if experiment == "E3":
            for block in self.sam.image_encoder.blocks:
                block.attn.qkv = LoRAQKV(block.attn.qkv, rank=4, alpha=4)
        if variant == "neck_norm":
            from segment_anything.modeling.common import LayerNorm2d

            for layer in sam.image_encoder.neck:
                if isinstance(layer, LayerNorm2d):
                    layer.requires_grad_(True)
        if variant == "hq_fusion":
            self.hq_refiner = HQFusion(
                early_channels=sam.image_encoder.patch_embed.proj.out_channels,
                late_channels=sam.prompt_encoder.embed_dim,
            )

    def encode(self, image: np.ndarray) -> Tensor | HQEmbedding:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected an H×W×3 uint8 RGB image")
        resized = np.array(self.resize.apply_image(image), copy=True)
        pixels = torch.from_numpy(resized).permute(2, 0, 1).contiguous().to(self.sam.device)
        pixels = self.sam.preprocess(pixels).unsqueeze(0)
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.experiment == "E3"):
            recompute = self.activation_checkpointing and self.training and torch.is_grad_enabled()
            if recompute or self.hq_refiner is not None:
                return self._encode_blocks(pixels, recompute=recompute)
            return self.sam.image_encoder(pixels)

    def _encode_blocks(self, pixels: Tensor, *, recompute: bool) -> Tensor | HQEmbedding:
        # Follow the pinned SAM encoder while capturing early features when needed.
        encoder = self.sam.image_encoder
        features = encoder.patch_embed(pixels)
        if encoder.pos_embed is not None:
            features = features + encoder.pos_embed
        early = None
        for index, block in enumerate(encoder.blocks):
            features = checkpoint(block, features, use_reentrant=False) if recompute else block(features)
            if self.hq_refiner is not None and index == FIRST_GLOBAL_VIT_B_BLOCK:
                early = features.permute(0, 3, 1, 2)
        late = encoder.neck(features.permute(0, 3, 1, 2))
        return late if early is None else HQEmbedding(early=early, late=late)

    def _decode_low_res(
        self, embedding: Tensor | HQEmbedding, coordinates: Tensor, mask_input: Tensor | None,
    ) -> Tensor:
        image_features = embedding.late if isinstance(embedding, HQEmbedding) else embedding
        prompt_encoder = self.sam.prompt_encoder
        with torch.no_grad():
            sparse, dense = prompt_encoder(points=None, boxes=coordinates, masks=mask_input)
            positions = prompt_encoder.get_dense_pe()
        low_res, _ = self.sam.mask_decoder(
            image_embeddings=image_features.to(self.sam.device),
            image_pe=positions,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        if self.hq_refiner is not None:
            if not isinstance(embedding, HQEmbedding):
                raise ValueError("HQ fusion requires early and late encoder features")
            low_res = self.hq_refiner(embedding, low_res)
        return low_res

    def decode_passes(
        self, embedding: Tensor | HQEmbedding, original_size: tuple[int, int], box: Sequence[float],
        passes: int = 1, *, on_pass_complete: Callable[[int], None] | None = None,
    ) -> tuple[Tensor, ...]:
        """Return each pass as original-size logits, reusing one image embedding and box."""
        if passes not in (1, 2):
            raise ValueError("Expected one or two decoder passes")
        scaled_box = self.resize.apply_boxes(np.asarray(box), original_size)
        coordinates = torch.as_tensor(scaled_box, device=self.sam.device, dtype=torch.float32)
        input_size = self.resize.get_preprocess_shape(*original_size, self.resize.target_length)
        predictions = []
        previous = None
        for pass_number in range(1, passes + 1):
            # SAM's mask prompt takes the raw logits on its padded low-resolution grid.
            mask_input = previous.detach().float() if previous is not None else None
            previous = self._decode_low_res(embedding, coordinates, mask_input)
            original_logits = self.sam.postprocess_masks(previous.float(), input_size, original_size)
            predictions.append(original_logits[0, 0])
            if on_pass_complete is not None:
                on_pass_complete(pass_number)
        return tuple(predictions)

    def decode(
        self, embedding: Tensor | HQEmbedding, original_size: tuple[int, int], box: Sequence[float],
    ) -> Tensor:
        return self.decode_passes(embedding, original_size, box)[0]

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
    variant: str = "standard",
) -> PolypSAM:
    if experiment not in {"E0", "E1", "E2", "E3"}:
        raise ValueError(f"Unknown experiment: {experiment}")
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"]()
    state = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
    sam.load_state_dict(state, strict=True)
    return PolypSAM(sam, experiment, activation_checkpointing, variant=variant).to(device).eval()
