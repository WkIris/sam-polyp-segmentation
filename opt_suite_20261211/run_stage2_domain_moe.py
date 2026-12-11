"""Stage 2: Domain-Aware MoE / Gated LoRA Router (inspired by SAM-Med3D-MoE, MICCAI 2024).

Compares:
  1. PatchGate (strictly single-pass, <0.5ms overhead, operates on frozen ViT patch_embed before Block 0)
  2. EmbGate   (semantic gate on frozen E0 image_encoder output, 50K params)
Tests both Hard Top-1 Sparse Routing and Soft Dynamic Gating with Specialist = E4_loose & Pure_loose & E3.
Trains strictly on 700 Kvasir train + 300 COCO replay (zero val/test leakage).
"""

from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance
from sklearn.metrics import roc_auc_score
from torch import nn

from common import (
    BASE_CKPT,
    CKPT_E3,
    CKPT_E4_LOOSE,
    CKPT_PURE_LOOSE,
    PROJECT_ROOT,
    boundary_iou,
    build_polyp_model,
    dice_iou,
    interior_point_prompt,
    load_pixels,
    load_train_and_val,
    setup_determinism,
    setup_paths,
    summarize_rows,
    write_csv,
    write_json,
)


class DomainGateMLP(nn.Module):
    """Lightweight domain router (~50K-150K params) predicting P(domain == polyp)."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def pool_descriptor(feat_bchw: torch.Tensor) -> torch.Tensor:
    """Pool [1, C, H, W] -> [3*C] (mean, std, max) descriptor."""
    mean_v = feat_bchw.mean(dim=(2, 3))
    std_v = feat_bchw.std(dim=(2, 3), unbiased=False)
    max_v = feat_bchw.amax(dim=(2, 3))
    return torch.cat([mean_v, std_v, max_v], dim=1).squeeze(0)


@torch.inference_mode()
def extract_descriptors(e0_sam, records: list[dict], device: torch.device, *, augment: bool = False):
    from segment_anything.utils.transforms import ResizeLongestSide

    resize = ResizeLongestSide(e0_sam.image_encoder.img_size)
    enc = e0_sam.image_encoder

    patch_feats, emb_feats, labels = [], [], []
    rng = np.random.default_rng(42)

    for idx, r in enumerate(records, 1):
        img, _ = load_pixels(PROJECT_ROOT, r)
        label = 1.0 if r["domain"] == "Kvasir" else 0.0
        views = [img]
        if augment:
            # Mild color/brightness/flip augmentation to improve OOD hospital robustness
            aug = img.transpose(Image.FLIP_LEFT_RIGHT) if rng.random() < 0.5 else img.copy()
            aug = ImageEnhance.Brightness(aug).enhance(float(rng.uniform(0.85, 1.15)))
            aug = ImageEnhance.Contrast(aug).enhance(float(rng.uniform(0.85, 1.15)))
            aug = ImageEnhance.Color(aug).enhance(float(rng.uniform(0.85, 1.15)))
            views.append(aug)

        for v in views:
            resized = np.array(resize.apply_image(np.asarray(v)), copy=True)
            pixels = torch.from_numpy(resized).permute(2, 0, 1).contiguous().to(device)
            pixels = e0_sam.preprocess(pixels).unsqueeze(0)

            p = enc.patch_embed(pixels)  # [1, 64, 64, 768]
            patch_desc = pool_descriptor(p.permute(0, 3, 1, 2).float()).cpu()

            x = p + enc.pos_embed if enc.pos_embed is not None else p
            for blk in enc.blocks:
                x = blk(x)
            emb = enc.neck(x.permute(0, 3, 1, 2))  # [1, 256, 64, 64]
            emb_desc = pool_descriptor(emb.float()).cpu()

            patch_feats.append(patch_desc)
            emb_feats.append(emb_desc)
            labels.append(label)

        if idx % 200 == 0:
            print(f"[Extract] {idx}/{len(records)}", flush=True)

    return torch.stack(patch_feats), torch.stack(emb_feats), torch.tensor(labels, dtype=torch.float32)


def train_gate(X_train: torch.Tensor, y_train: torch.Tensor, device: torch.device, seed: int = 42):
    torch.manual_seed(seed)
    gate = DomainGateMLP(X_train.shape[1], hidden_dim=64, dropout=0.3).to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)

    X_t = X_train.to(device)
    # Mild label smoothing (0.02) to keep calibrated probabilities
    y_smooth = y_train.to(device) * 0.96 + 0.02

    # Class balance weight (700 polyp vs 300 coco -> weight coco higher)
    pos_count = float((y_train > 0.5).sum())
    neg_count = float((y_train <= 0.5).sum())
    weights = torch.where(y_train.to(device) > 0.5, 1.0, pos_count / max(neg_count, 1.0))

    gate.train()
    for _ in range(80):
        noise = torch.randn_like(X_t) * 0.02
        logits = gate(X_t + noise)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y_smooth, reduction="none")
        loss = (bce * weights).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    gate.eval()
    return gate


class DynamicGatedPolypSAM:
    """Single-pass Domain-Aware Gated LoRA + Decoder MoE wrapper.

    Before ViT Block 0, evaluates frozen `patch_embed` through lightweight `PatchGate` (<0.3ms)
    to obtain domain gate g = P(polyp | x).
      - mode='hard': if g >= 0.5 uses specialist expert (alpha=1); else generalist E0 (alpha=0).
      - mode='soft': dynamically sets LoRA scale = g and blends decoder params (1-g)*E0 + g*spec.
    """

    def __init__(self, base_path: Path, specialist_ckpt: Path, gate: DomainGateMLP, device: torch.device, mode: str = "hard"):
        setup_paths()
        from sam_polyp.model import build_model
        from segment_anything import SamPredictor

        self.device = device
        self.mode = mode
        self.gate = gate.to(device).eval()

        record = torch.load(specialist_ckpt, map_location="cpu", weights_only=True)
        self.model = build_polyp_model(base_path, record["experiment"], device, variant=record.get("variant", "standard")).eval()
        self.e0_params = {
            n: p.detach().clone()
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }
        self.spec_delta = {
            n: record["delta"][n].to(device=device, dtype=p.dtype)
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }
        self.predictor = SamPredictor(self.model.sam)
        self._current_alpha = -1.0

    @torch.no_grad()
    def _set_alpha(self, alpha: float) -> None:
        if abs(alpha - self._current_alpha) < 1e-6:
            return
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            ft_val = self.spec_delta[name]
            if name.endswith(".q_up.weight") or name.endswith(".v_up.weight"):
                param.copy_(ft_val * alpha)
            elif name.endswith(".q_down.weight") or name.endswith(".v_down.weight"):
                param.copy_(ft_val)
            else:
                param.copy_(self.e0_params[name] * (1.0 - alpha) + ft_val * alpha)
        self._current_alpha = alpha

    @torch.inference_mode()
    def set_image_with_routing(self, image_np: np.ndarray, *, precomputed_gate_prob: float | None = None) -> tuple[float, float]:
        t0 = time.perf_counter()
        if precomputed_gate_prob is None:
            resized = self.model.resize.apply_image(image_np)
            pixels = torch.from_numpy(np.array(resized, copy=True)).permute(2, 0, 1).contiguous().to(self.device)
            pixels = self.model.sam.preprocess(pixels).unsqueeze(0)
            p = self.model.sam.image_encoder.patch_embed(pixels)
            desc = pool_descriptor(p.permute(0, 3, 1, 2).float()).unsqueeze(0)
            prob = float(torch.sigmoid(self.gate(desc)).item())
        else:
            prob = precomputed_gate_prob
        gate_ms = (time.perf_counter() - t0) * 1000.0

        alpha = (1.0 if prob >= 0.5 else 0.0) if self.mode == "hard" else prob
        self._set_alpha(alpha)
        self.predictor.set_image(image_np)
        return prob, gate_ms


def evaluate_moe(moe: DynamicGatedPolypSAM, val_suites, label: str, precomputed_probs: dict | None = None):
    setup_paths()
    from e4_loose_prompts import stress_boxes

    rows = []
    gate_stats = {"Kvasir": [], "COCO": []}
    gate_times = []

    with torch.inference_mode():
        for dataset, records, _ in val_suites:
            for idx, record in enumerate(records, 1):
                image, truth = load_pixels(PROJECT_ROOT, record)
                boxes = record["boxes"].copy()
                if dataset == "Kvasir":
                    boxes.update(stress_boxes(boxes["exact"], image.size))

                key = (dataset, str(record["image_id"]), str(record["instance_id"]))
                p_override = precomputed_probs[key] if precomputed_probs is not None else None
                prob, gate_ms = moe.set_image_with_routing(np.asarray(image), precomputed_gate_prob=p_override)
                gate_stats[dataset].append(prob)
                gate_times.append(gate_ms)

                conds = ("exact", "jitter", "loose15", "loose30") if dataset == "Kvasir" else ("exact", "jitter")
                for condition in conds:
                    box = np.asarray(boxes[condition], dtype=np.float32)
                    pred = moe.predictor.predict(box=box, multimask_output=False)[0][0].astype(bool)
                    d, j = dice_iou(pred, truth)
                    row = {
                        "model": label, "dataset": dataset,
                        "image_id": str(record["image_id"]), "instance_id": str(record["instance_id"]),
                        "condition": condition, "area_group": record.get("area_group", ""),
                        "dice": d, "iou": j, "gate_prob": prob,
                    }
                    if dataset == "Kvasir":
                        row["boundary_iou"] = boundary_iou(pred, truth)
                    rows.append(row)

                px, py = interior_point_prompt(truth)
                pred = moe.predictor.predict(
                    point_coords=np.array([[px, py]], dtype=np.float32),
                    point_labels=np.array([1], dtype=np.int32),
                    multimask_output=False,
                )[0][0].astype(bool)
                d, j = dice_iou(pred, truth)
                row = {
                    "model": label, "dataset": dataset,
                    "image_id": str(record["image_id"]), "instance_id": str(record["instance_id"]),
                    "condition": "point1", "area_group": record.get("area_group", ""),
                    "dice": d, "iou": j, "gate_prob": prob,
                }
                if dataset == "Kvasir":
                    row["boundary_iou"] = boundary_iou(pred, truth)
                rows.append(row)

            moe.predictor.reset_image()

    y_true = [1] * len(gate_stats["Kvasir"]) + [0] * len(gate_stats["COCO"])
    y_prob = gate_stats["Kvasir"] + gate_stats["COCO"]
    acc_k = float(np.mean([p >= 0.5 for p in gate_stats["Kvasir"]]))
    acc_c = float(np.mean([p < 0.5 for p in gate_stats["COCO"]]))
    summary = summarize_rows(rows)
    summary["routing"] = {
        "kvasir_val_acc_pct": 100.0 * acc_k,
        "coco_val_acc_pct": 100.0 * acc_c,
        "overall_val_acc_pct": 100.0 * float(np.mean([(p >= 0.5) == bool(y) for p, y in zip(y_prob, y_true)])),
        "val_auroc": float(roc_auc_score(y_true, y_prob)),
        "kvasir_mean_gate": float(np.mean(gate_stats["Kvasir"])),
        "coco_mean_gate": float(np.mean(gate_stats["COCO"])),
        "avg_gate_overhead_ms": float(np.mean(gate_times)),
    }
    return summary, rows


def main() -> None:
    setup_paths()
    setup_determinism()
    from sam_polyp.model import build_model

    out_dir = Path("/workspace/sam-polyp-a-20261125/outputs/opt_suite_20261211/stage2_domain_moe")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    polyp_train, coco_replay, val_suites = load_train_and_val()
    train_records = polyp_train + coco_replay
    val_records = []
    val_keys = []
    for ds, recs, _ in val_suites:
        for r in recs:
            val_records.append(dict(r, domain=ds))
            val_keys.append((ds, str(r["image_id"]), str(r["instance_id"])))

    t0 = time.perf_counter()
    e0_model = build_model(BASE_CKPT, "E0", device).eval()
    print("Extracting frozen E0 descriptors on 1,000 train images (2 views = 2,000)...", flush=True)
    X_patch_tr, X_emb_tr, y_tr = extract_descriptors(e0_model.sam, train_records, device, augment=True)
    print("Extracting frozen E0 descriptors on 250 val images...", flush=True)
    X_patch_va, X_emb_va, y_va = extract_descriptors(e0_model.sam, val_records, device, augment=False)
    del e0_model
    gc.collect()
    torch.cuda.empty_cache()

    print("Training PatchGate (single-pass, 148K params) and EmbGate (semantic, 50K params)...", flush=True)
    patch_gate = train_gate(X_patch_tr, y_tr, device, seed=42)
    emb_gate = train_gate(X_emb_tr, y_tr, device, seed=42)

    torch.save({"state_dict": patch_gate.state_dict(), "in_dim": int(X_patch_tr.shape[1]), "hidden_dim": 64}, out_dir / "patch_gate.pt")
    torch.save({"state_dict": emb_gate.state_dict(), "in_dim": int(X_emb_tr.shape[1]), "hidden_dim": 64}, out_dir / "emb_gate.pt")

    with torch.inference_mode():
        p_patch = torch.sigmoid(patch_gate(X_patch_va.to(device))).cpu().numpy()
        p_emb = torch.sigmoid(emb_gate(X_emb_va.to(device))).cpu().numpy()

    router_audit = {}
    for name, probs in (("PatchGate_single_pass", p_patch), ("EmbGate_semantic", p_emb)):
        yv = y_va.numpy()
        router_audit[name] = {
            "params": int(sum(p.numel() for p in (patch_gate if "Patch" in name else emb_gate).parameters())),
            "kvasir_acc_pct": 100.0 * float(np.mean(probs[yv > 0.5] >= 0.5)),
            "coco_acc_pct": 100.0 * float(np.mean(probs[yv < 0.5] < 0.5)),
            "overall_acc_pct": 100.0 * float(np.mean((probs >= 0.5) == (yv > 0.5))),
            "auroc": float(roc_auc_score(yv, probs)),
            "kvasir_min_prob": float(probs[yv > 0.5].min()),
            "coco_max_prob": float(probs[yv < 0.5].max()),
        }
    write_json(out_dir / "router_audit.json", router_audit)
    print("Router Audit:", router_audit, flush=True)

    emb_prob_map = {k: float(p) for k, p in zip(val_keys, p_emb)}

    # Evaluate key MoE configurations on frozen validation set
    configs = [
        ("MoE_PatchHard_E4Loose", CKPT_E4_LOOSE, "hard", None),
        ("MoE_PatchSoft_E4Loose", CKPT_E4_LOOSE, "soft", None),
        ("MoE_PatchHard_PureLoose", CKPT_PURE_LOOSE, "hard", None),
        ("MoE_PatchHard_E3", CKPT_E3, "hard", None),
        ("MoE_EmbHard_E4Loose", CKPT_E4_LOOSE, "hard", emb_prob_map),
    ]

    all_summaries = {"router_audit": router_audit}
    for label, ckpt, mode, p_map in configs:
        moe = DynamicGatedPolypSAM(BASE_CKPT, ckpt, patch_gate, device, mode=mode)
        summary, rows = evaluate_moe(moe, val_suites, label, precomputed_probs=p_map)
        all_summaries[label] = summary
        write_csv(out_dir / f"{label}_per_sample.csv", rows)
        write_json(out_dir / "summary.json", all_summaries)
        kj = summary["Kvasir/jitter"]["dice_pct"]
        kl30 = summary["Kvasir/loose30"]["dice_pct"]
        cj = summary["COCO/jitter"]["iou_pct"]
        cp1 = summary["COCO/point1"]["iou_pct"]
        rt = summary["routing"]
        print(
            f"DONE {label:25s} | Kvasir jitter={kj:.2f}% loose30={kl30:.2f}% "
            f"| COCO jitter={cj:.2f}% pt1={cp1:.2f}% | GateAcc={rt['overall_val_acc_pct']:.2f}% ({rt['avg_gate_overhead_ms']:.2f}ms)",
            flush=True,
        )
        del moe
        gc.collect()
        torch.cuda.empty_cache()

    print(f"ALL STAGE 2 COMPLETE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
