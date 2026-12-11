"""Stage 4: Conv-LoRA (ICLR 2024) Architecture Upgrade vs Standard Linear LoRA (E3).

Reference: Zhong et al., "Convolution Meets LoRA: Parameter Efficient Finetuning for Segment Anything Model", ICLR 2024.

Injects a lightweight multi-scale Depthwise Conv-MoE bottleneck directly inside SAM ViT's Q/V LoRA
(operating on the native 2D spatial token grid [B, H, W, rank]), providing local spatial inductive
bias for blurry-boundary and small polyps while preserving zero-initialization at step 0.

Trained from E0 for 5 epochs on the exact 700 Kvasir train split matching E3's protocol.
"""

from __future__ import annotations

import gc
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from common import (
    BASE_CKPT,
    PROJECT_ROOT,
    evaluate_predictor_on_val,
    load_pixels,
    load_train_and_val,
    setup_determinism,
    setup_paths,
    write_csv,
    write_json,
)


class SpatialConvMoEBottleneck(nn.Module):
    """Ultra-lightweight multi-scale depthwise conv MoE inside LoRA bottleneck (ICLR 2024 Conv-LoRA)."""

    def __init__(self, rank: int):
        super().__init__()
        self.dw_fine = nn.Conv2d(rank, rank, kernel_size=3, padding=1, groups=rank, bias=False)
        self.dw_wide = nn.Conv2d(rank, rank, kernel_size=3, padding=2, dilation=2, groups=rank, bias=False)
        self.pw = nn.Conv2d(rank, rank, kernel_size=1, bias=False)
        self.gate = nn.Linear(rank, 2)
        self.act = nn.GELU()

    def forward(self, h: Tensor) -> Tensor:
        # h: [B, H, W, rank]
        x = h.permute(0, 3, 1, 2).contiguous()  # [B, rank, H, W]
        pooled = x.mean(dim=(2, 3))             # [B, rank]
        w = torch.softmax(self.gate(pooled), dim=-1)  # [B, 2]
        f1 = self.dw_fine(x)
        f2 = self.dw_wide(x)
        mixed = w[:, 0:1, None, None] * f1 + w[:, 1:2, None, None] * f2
        out = self.pw(self.act(mixed))
        return h + out.permute(0, 2, 3, 1).contiguous()


class ConvLoRAQKV(nn.Module):
    """Drop-in replacement for LoRAQKV with spatial Conv-MoE bottleneck on Q and V."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: int = 4):
        super().__init__()
        width = base.in_features
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.q_down = nn.Linear(width, rank, bias=False)
        self.q_conv = SpatialConvMoEBottleneck(rank)
        self.q_up = nn.Linear(rank, width, bias=False)
        self.v_down = nn.Linear(width, rank, bias=False)
        self.v_conv = SpatialConvMoEBottleneck(rank)
        self.v_up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.q_up.weight)
        nn.init.zeros_(self.v_up.weight)

    def forward(self, features: Tensor) -> Tensor:
        query, key, value = self.base(features).chunk(3, dim=-1)
        hq = self.q_conv(self.q_down(features))
        hv = self.v_conv(self.v_down(features))
        query = query + self.q_up(hq) * self.scale
        value = value + self.v_up(hv) * self.scale
        return torch.cat((query, key, value), dim=-1)


def build_conv_lora_model(base_path: Path, device: torch.device, *, rank: int = 4, alpha: int = 4):
    setup_paths()
    from sam_polyp.model import PolypSAM
    from segment_anything import sam_model_registry

    sam = sam_model_registry["vit_b"]()
    state = torch.load(base_path, map_location="cpu", weights_only=True)
    sam.load_state_dict(state, strict=True)
    model = PolypSAM(sam, "E0", activation_checkpointing=True)
    model.experiment = "E3"
    model.sam.mask_decoder.requires_grad_(True)
    for block in model.sam.image_encoder.blocks:
        block.attn.qkv = ConvLoRAQKV(block.attn.qkv, rank=rank, alpha=alpha)
    return model.to(device)


def main() -> None:
    setup_paths()
    setup_determinism()
    from evaluate_sam import make_boxes
    from sam_polyp.evaluate import SAM_REVISION, file_hash
    from sam_polyp.train import save_checkpoint, segmentation_loss
    from segment_anything import SamPredictor

    out_dir = Path("/workspace/sam-polyp-a-20261125/outputs/opt_suite_20261211/stage4_conv_lora")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    seed = 42
    epochs = 5
    lr = 1e-4

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    polyp_train, _, val_suites = load_train_and_val()

    model = build_conv_lora_model(BASE_CKPT, device, rank=4, alpha=4)
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    # Standard E3 has 4,205,796 trainable params; Conv-LoRA adds only ~2,304 params!
    print(f"Conv-LoRA trainable parameters: {n_trainable:,} (+{n_trainable - 4205796:,} over standard E3)", flush=True)

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(polyp_train), eta_min=1e-5)

    base_sha = file_hash(BASE_CKPT)
    config = {
        "run_label": "E3_ConvLoRA",
        "method": "Conv-LoRA (ICLR 2024): multi-scale depthwise Conv-MoE bottleneck (3x3 d=1 & d=2) inside ViT Q/V LoRA",
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "lr_schedule": "cosine_to_1e-5",
        "trainable_params": n_trainable,
        "extra_params_over_E3": n_trainable - 4205796,
        "base_sha256": base_sha,
    }
    write_json(out_dir / "config.json", config)

    history = []
    best_dice = -1.0
    best_epoch = 0
    t_total = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        model.train()

        rng = random.Random(f"conv_lora:{seed}:order:{epoch}")
        order = list(polyp_train)
        rng.shuffle(order)

        losses = []
        for step, record in enumerate(order, 1):
            image, truth = load_pixels(PROJECT_ROOT, record)
            img_np = np.asarray(image)
            box = make_boxes(truth, f"train:{seed}:{epoch}:Kvasir:{record['image_id']}:")["jitter"]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img_np, box)
                loss = segmentation_loss(logits, truth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=float("inf"), error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))

            if step == 1 or step % 200 == 0 or step == len(order):
                print(
                    f"[Conv-LoRA] epoch {epoch}/{epochs} step {step}/{len(order)} "
                    f"lr={optimizer.param_groups[0]['lr']:.2e} elapsed={time.perf_counter()-t_ep:.1f}s",
                    flush=True,
                )

        train_sec = time.perf_counter() - t_ep
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

        model.eval()
        predictor = SamPredictor(model.sam)
        val_summary, val_rows = evaluate_predictor_on_val(
            predictor, val_suites, f"ConvLoRA_ep{epoch}", include_point=True, include_boundary=True
        )
        kj = val_summary["Kvasir/jitter"]["dice_pct"]
        kb = val_summary["Kvasir/jitter"]["boundary_iou_pct"]
        kl30 = val_summary["Kvasir/loose30"]["dice_pct"]
        cj = val_summary["COCO/jitter"]["iou_pct"]

        state = {
            "experiment": "E3_ConvLoRA",
            "sam_revision": SAM_REVISION,
            "base_sha256": base_sha,
            "epoch": epoch,
            "delta": model.delta_state_dict(),
            "config": config,
        }
        save_checkpoint(out_dir / f"epoch_{epoch}.pt", state)
        if kj > best_dice:
            best_dice = kj
            best_epoch = epoch
            save_checkpoint(out_dir / "best.pt", state)
            write_csv(out_dir / "best_val_per_sample.csv", val_rows)

        ep_record = {
            "epoch": epoch,
            "train_seconds": round(train_sec, 2),
            "peak_gpu_gib": round(peak_gib, 3),
            "train_loss": statistics.mean(losses),
            "metrics": val_summary,
            "is_best": epoch == best_epoch,
        }
        history.append(ep_record)
        write_json(out_dir / "history.json", history)
        print(
            f"DONE Conv-LoRA ep{epoch} | Kvasir jitter={kj:.2f}% (BIoU={kb:.2f}%) loose30={kl30:.2f}% "
            f"| COCO jitter={cj:.2f}% | best=ep{best_epoch} ({best_dice:.2f}%) | {train_sec:.1f}s",
            flush=True,
        )

    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"ALL STAGE 4 COMPLETE in {time.perf_counter() - t_total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
