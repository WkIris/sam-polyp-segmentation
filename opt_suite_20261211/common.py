"""Shared utilities matching B's frozen validation protocol exactly (no test leakage)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image

CLOUD_ROOT = Path("/workspace/sam-polyp-a-20261125")
E4_BUNDLE = CLOUD_ROOT / "outputs/e4_final_round_20261202"
PROJECT_ROOT = E4_BUNDLE / "project"
BASE_CKPT = CLOUD_ROOT / "checkpoints/sam_vit_b_01ec64.pth"
SAM_VENDOR = CLOUD_ROOT / "vendor/segment-anything-6fdee8f2727f4506cfbbe553e23b895e27956588"
VAL_GROUPS_CSV = E4_BUNDLE / "groups/val_groups.csv"

CKPT_E3 = PROJECT_ROOT / "handoffs/20261129_A/outputs/E3/best.pt"
CKPT_E4_SEALED = PROJECT_ROOT / "reference/E4_replay_epoch3.pt"
CKPT_E4_MATCHED = PROJECT_ROOT / "runs/matched_e4/epoch_3.pt"
CKPT_E4_LOOSE = PROJECT_ROOT / "runs/matched_loose/epoch_3.pt"
CKPT_PURE_LOOSE = CLOUD_ROOT / "outputs/E3_candidate_followup_20261130/training/loose/42/best.pt"


def setup_paths() -> None:
    for p in (
        str(SAM_VENDOR),
        str(PROJECT_ROOT / "handoffs/20261129_A"),
        str(PROJECT_ROOT / "baseline"),
        str(E4_BUNDLE / "ops"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def setup_determinism() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)


def dice_iou(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    pred = np.asarray(pred, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    inter = int(np.logical_and(pred, truth).sum())
    union = int(np.logical_or(pred, truth).sum())
    denom = int(pred.sum()) + int(truth.sum())
    return (2.0 * inter / denom if denom else 1.0, inter / union if union else 1.0)


def _erode_rows(mask: np.ndarray, radius: int) -> np.ndarray:
    window = 2 * radius + 1
    height, width = mask.shape
    eroded = np.zeros_like(mask)
    if width >= window:
        prefix = np.empty((height, width + 1), dtype=np.int32)
        prefix[:, 0] = 0
        np.cumsum(mask, axis=1, dtype=prefix.dtype, out=prefix[:, 1:])
        eroded[:, radius:-radius] = prefix[:, window:] - prefix[:, :-window] == window
    return eroded


def boundary_iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """Cheng et al. (CVPR 2021) Boundary IoU with 2% image-diagonal band."""
    radius = max(1, round(0.02 * math.hypot(*truth.shape)))

    def inner_boundary(mask: np.ndarray) -> np.ndarray:
        mask = mask.astype(bool, copy=False)
        eroded = _erode_rows(_erode_rows(mask, radius).T, radius).T
        return mask & ~eroded

    return dice_iou(inner_boundary(pred), inner_boundary(truth))[1]


def interior_point_prompt(truth: np.ndarray) -> tuple[float, float]:
    """Deterministic single foreground click: interior point closest to mask centroid.

    Falls back cleanly to distance-transform peak if scipy is available, or centroid-nearest
    foreground pixel so it is guaranteed inside the object (even for C-shaped masks).
    """
    try:
        from scipy.ndimage import distance_transform_edt

        dist = distance_transform_edt(truth)
        idx = int(np.argmax(dist))
        y, x = divmod(idx, truth.shape[1])
        return float(x), float(y)
    except Exception:
        ys, xs = np.where(truth)
        cy, cx = float(ys.mean()), float(xs.mean())
        best = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
        return float(xs[best]), float(ys[best])


def load_pixels(root: Path, record: dict) -> tuple[Image.Image, np.ndarray]:
    with Image.open(root / record["image_path"]) as im:
        image = im.convert("RGB")
    with Image.open(root / record["mask_path"]) as im:
        truth = np.asarray(im.convert("L")) >= 128
    assert truth.shape == (image.height, image.width) and truth.any()
    return image, truth


def load_train_and_val():
    setup_paths()
    import train_matched

    polyp_train, coco_replay, val_suites = train_matched.load_inputs(PROJECT_ROOT)
    return polyp_train, coco_replay, val_suites


def load_val_groups() -> dict[str, str]:
    groups = {}
    with VAL_GROUPS_CSV.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            groups[str(row["image_id"])] = str(row["group_id"])
    return groups


def build_polyp_model(base_path: Path, experiment: str, device: torch.device, variant: str = "standard"):
    """Build PolypSAM supporting both older handoff sam_polyp and neck_norm variant."""
    setup_paths()
    from sam_polyp.model import build_model

    model = build_model(base_path, experiment, device)
    if variant == "neck_norm":
        from segment_anything.modeling.common import LayerNorm2d

        for layer in model.sam.image_encoder.neck:
            if isinstance(layer, LayerNorm2d):
                layer.requires_grad_(True)
    return model


def load_wise_ft_model(
    base_path: Path,
    weights_path: Path,
    alpha: float,
    device: torch.device,
):
    """Exact WiSE-FT (CVPR 2022) interpolation W(alpha) = (1-alpha)*W_0 + alpha*W_ft.

    Because LoRA is additive W_0 + scale * (B @ A), multiplying LoRA up-projections (q_up, v_up)
    by alpha and linearly interpolating trainable mask_decoder / neck_norm parameters with E0
    produces the EXACT mathematical WiSE-FT weights with zero approximation error.
    """
    if alpha <= 0.0:
        return build_polyp_model(base_path, "E0", device).eval()

    record = torch.load(weights_path, map_location="cpu", weights_only=True)
    variant = record.get("variant", "standard")
    experiment = record["experiment"]

    model = build_polyp_model(base_path, experiment, device, variant=variant)
    e0_state = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    delta = record["delta"]

    with torch.no_grad():
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            ft_val = delta[name].to(device=param.device, dtype=param.dtype)
            if name.endswith(".q_up.weight") or name.endswith(".v_up.weight"):
                param.copy_(ft_val * float(alpha))
            elif name.endswith(".q_down.weight") or name.endswith(".v_down.weight"):
                param.copy_(ft_val)
            else:
                base_val = e0_state[name].to(device=param.device, dtype=param.dtype)
                param.copy_(base_val * (1.0 - float(alpha)) + ft_val * float(alpha))
    return model.eval()


def evaluate_predictor_on_val(
    predictor,
    val_suites,
    label: str,
    *,
    include_point: bool = True,
    include_boundary: bool = True,
) -> tuple[dict, list[dict]]:
    setup_paths()
    from e4_loose_prompts import stress_boxes

    rows = []
    with torch.inference_mode():
        for dataset, records, _ in val_suites:
            for idx, record in enumerate(records, 1):
                image, truth = load_pixels(PROJECT_ROOT, record)
                boxes = record["boxes"].copy()
                if dataset == "Kvasir":
                    boxes.update(stress_boxes(boxes["exact"], image.size))
                predictor.set_image(np.asarray(image))

                conds = ("exact", "jitter", "loose15", "loose30") if dataset == "Kvasir" else ("exact", "jitter")
                for condition in conds:
                    box = np.asarray(boxes[condition], dtype=np.float32)
                    pred = predictor.predict(box=box, multimask_output=False)[0][0].astype(bool)
                    d, j = dice_iou(pred, truth)
                    row = {
                        "model": label,
                        "dataset": dataset,
                        "image_id": str(record["image_id"]),
                        "instance_id": str(record["instance_id"]),
                        "condition": condition,
                        "area_group": record.get("area_group", ""),
                        "dice": d,
                        "iou": j,
                    }
                    if include_boundary and dataset == "Kvasir":
                        row["boundary_iou"] = boundary_iou(pred, truth)
                    rows.append(row)

                if include_point:
                    px, py = interior_point_prompt(truth)
                    pred = predictor.predict(
                        point_coords=np.array([[px, py]], dtype=np.float32),
                        point_labels=np.array([1], dtype=np.int32),
                        multimask_output=False,
                    )[0][0].astype(bool)
                    d, j = dice_iou(pred, truth)
                    row = {
                        "model": label,
                        "dataset": dataset,
                        "image_id": str(record["image_id"]),
                        "instance_id": str(record["instance_id"]),
                        "condition": "point1",
                        "area_group": record.get("area_group", ""),
                        "dice": d,
                        "iou": j,
                    }
                    if include_boundary and dataset == "Kvasir":
                        row["boundary_iou"] = boundary_iou(pred, truth)
                    rows.append(row)

                if idx % 50 == 0:
                    print(f"[{label}] {dataset} {idx}/{len(records)}", flush=True)
            predictor.reset_image()

    return summarize_rows(rows), rows


def summarize_rows(rows: list[dict]) -> dict:
    summary = {}
    keys = sorted({(r["dataset"], r["condition"]) for r in rows})
    for ds, cond in keys:
        bucket = [r for r in rows if r["dataset"] == ds and r["condition"] == cond]
        entry = {
            "n": len(bucket),
            "dice_pct": 100.0 * mean(r["dice"] for r in bucket),
            "iou_pct": 100.0 * mean(r["iou"] for r in bucket),
        }
        if "boundary_iou" in bucket[0]:
            entry["boundary_iou_pct"] = 100.0 * mean(r["boundary_iou"] for r in bucket)
        summary[f"{ds}/{cond}"] = entry
        if ds == "COCO":
            small = [r for r in bucket if r.get("area_group") == "small"]
            if small:
                summary[f"COCO_small/{cond}"] = {
                    "n": len(small),
                    "dice_pct": 100.0 * mean(r["dice"] for r in small),
                    "iou_pct": 100.0 * mean(r["iou"] for r in small),
                }
    return summary


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
