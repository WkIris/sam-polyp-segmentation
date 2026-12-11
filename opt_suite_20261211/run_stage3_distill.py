"""Stage 3: Label-Free Dual-Level Self-Distillation (E4-Distill) vs E4-Replay.

Matches B's E4_replay / E4_loose protocol identically:
  - Starts from E3 (seed=42), 3 epochs, 1000 steps/epoch (700 Kvasir + 300 COCO),
    AdamW(lr=1e-5, wd=0.01), BF16, activation checkpointing.
  - Kvasir steps: exact supervised Dice+BCE with 25% loose-box expansion (same as E4_loose).
  - COCO steps: ZERO COCO ground-truth pixel masks used in the loss!
    Instead, frozen original SAM (E0) acts as Teacher to supervise Student via:
      L_coco = SoftBCE(s_logits, sigmoid(t_logits)) + SoftDice(s_prob, t_prob)
               + 0.5 * (1 - CosineSim(s_emb, t_emb))
"""

from __future__ import annotations

import gc
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    BASE_CKPT,
    CKPT_E3,
    PROJECT_ROOT,
    evaluate_predictor_on_val,
    load_pixels,
    load_train_and_val,
    setup_determinism,
    setup_paths,
    write_csv,
    write_json,
)


def distillation_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    s_emb: torch.Tensor,
    t_emb: torch.Tensor,
    feat_weight: float = 0.5,
) -> tuple[torch.Tensor, float, float]:
    s_log = s_logits.float()
    t_prob = torch.sigmoid(t_logits.float().detach())
    s_prob = torch.sigmoid(s_log)

    bce_kd = F.binary_cross_entropy_with_logits(s_log, t_prob)
    dice_kd = 1.0 - (2.0 * (s_prob * t_prob).sum() + 1.0) / (s_prob.sum() + t_prob.sum() + 1.0)
    mask_kd = bce_kd + dice_kd

    feat_kd = (1.0 - F.cosine_similarity(s_emb.float(), t_emb.float().detach(), dim=1)).mean()
    total = mask_kd + feat_weight * feat_kd
    return total, float(mask_kd.detach()), float(feat_kd.detach())


def main() -> None:
    setup_paths()
    setup_determinism()
    from e4_loose_prompts import replay_training_box
    from evaluate_sam import make_boxes
    from sam_polyp.evaluate import SAM_REVISION, file_hash, load_for_inference
    from sam_polyp.model import build_model
    from sam_polyp.train import save_checkpoint, segmentation_loss
    from segment_anything import SamPredictor
    import train_matched

    out_dir = Path("/workspace/sam-polyp-a-20261125/outputs/opt_suite_20261211/stage3_distill")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    seed = 42
    epochs = 3
    lr = 1e-5
    feat_weight = 0.5

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    polyp_train, coco_replay, val_suites = load_train_and_val()

    # Load frozen Teacher (E0) and trainable Student (initialized from E3)
    teacher = build_model(BASE_CKPT, "E0", device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = load_for_inference(BASE_CKPT, CKPT_E3, device)
    student.activation_checkpointing = True
    params = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    base_sha = file_hash(BASE_CKPT)
    config = {
        "run_label": "E4_distill_loose",
        "method": "Label-free dual-level self-distillation (mask soft BCE+Dice + encoder cosine feature KD) + 25% Kvasir loose box",
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "feat_weight": feat_weight,
        "uses_coco_gt_masks": False,
        "base_sha256": base_sha,
        "start_ckpt": str(CKPT_E3),
    }
    write_json(out_dir / "config.json", config)

    history = []
    t_total = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        student.train()
        records = train_matched.epoch_samples(polyp_train, coco_replay, "replay", seed, epoch, smoke=False)

        kvasir_losses, coco_mask_kd, coco_feat_kd = [], [], []
        for step, record in enumerate(records, 1):
            image, truth = load_pixels(PROJECT_ROOT, record)
            img_np = np.asarray(image)
            boxes = make_boxes(
                truth,
                f"train:{seed}:{epoch}:{record['domain']}:{record['image_id']}:{record['instance_id']}",
            )
            box = boxes["jitter"]

            optimizer.zero_grad(set_to_none=True)
            if record["domain"] == "Kvasir":
                box = replay_training_box(
                    "kvasir", box, boxes["exact"], image.size,
                    seed=seed, epoch=epoch, image_id=record["image_id"],
                )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = student(img_np, box)
                    loss = segmentation_loss(logits, truth)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=float("inf"), error_if_nonfinite=True)
                optimizer.step()
                kvasir_losses.append(float(loss.detach()))
            else:
                # Label-free COCO step: NEVER pass `truth` to the loss!
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    t_emb = teacher.encode(img_np)
                    t_logits = teacher.decode(t_emb, img_np.shape[:2], box)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s_emb = student.encode(img_np)
                    s_logits = student.decode(s_emb, img_np.shape[:2], box)
                    loss, m_kd, f_kd = distillation_loss(s_logits, t_logits, s_emb, t_emb, feat_weight=feat_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, max_norm=float("inf"), error_if_nonfinite=True)
                optimizer.step()
                coco_mask_kd.append(m_kd)
                coco_feat_kd.append(f_kd)

            if step == 1 or step % 200 == 0 or step == len(records):
                print(
                    f"[E4_distill] epoch {epoch}/{epochs} step {step}/{len(records)} "
                    f"elapsed={time.perf_counter()-t_ep:.1f}s",
                    flush=True,
                )

        train_sec = time.perf_counter() - t_ep
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

        state = {
            "experiment": "E3",
            "variant": "standard",
            "run_label": "E4_distill_loose",
            "sam_revision": SAM_REVISION,
            "base_sha256": base_sha,
            "epoch": epoch,
            "delta": student.delta_state_dict(),
            "config": config,
        }
        save_checkpoint(out_dir / f"epoch_{epoch}.pt", state)

        # Full frozen validation evaluation (exact, jitter, loose15, loose30, point1, Boundary IoU)
        student.eval()
        predictor = SamPredictor(student.sam)
        val_summary, val_rows = evaluate_predictor_on_val(
            predictor, val_suites, f"E4_distill_ep{epoch}", include_point=True, include_boundary=True
        )
        write_csv(out_dir / f"val_epoch_{epoch}_per_sample.csv", val_rows)

        ep_record = {
            "epoch": epoch,
            "train_seconds": round(train_sec, 2),
            "peak_gpu_gib": round(peak_gib, 3),
            "kvasir_loss": statistics.mean(kvasir_losses),
            "coco_mask_kd": statistics.mean(coco_mask_kd),
            "coco_feat_kd": statistics.mean(coco_feat_kd),
            "metrics": val_summary,
        }
        history.append(ep_record)
        write_json(out_dir / "history.json", history)

        kj = val_summary["Kvasir/jitter"]["dice_pct"]
        kl30 = val_summary["Kvasir/loose30"]["dice_pct"]
        cj = val_summary["COCO/jitter"]["iou_pct"]
        cp1 = val_summary["COCO/point1"]["iou_pct"]
        print(
            f"DONE E4_distill ep{epoch} | Kvasir jitter={kj:.2f}% loose30={kl30:.2f}% "
            f"| COCO jitter={cj:.2f}% pt1={cp1:.2f}% | train={train_sec:.1f}s peak={peak_gib:.2f}GiB",
            flush=True,
        )

    del teacher, student, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"ALL STAGE 3 COMPLETE in {time.perf_counter() - t_total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
