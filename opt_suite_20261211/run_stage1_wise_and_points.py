"""Stage 1: Exact WiSE-FT (CVPR 2022) Pareto curve + 1-Point Prompt Audit on frozen validation sets."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import torch

from common import (
    BASE_CKPT,
    CKPT_E3,
    CKPT_E4_LOOSE,
    CKPT_E4_SEALED,
    CKPT_PURE_LOOSE,
    evaluate_predictor_on_val,
    load_train_and_val,
    load_wise_ft_model,
    setup_determinism,
    setup_paths,
    write_csv,
    write_json,
)


def main() -> None:
    setup_paths()
    setup_determinism()
    from segment_anything import SamPredictor

    out_dir = Path("/workspace/sam-polyp-a-20261125/outputs/opt_suite_20261211/stage1_wise_ft")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    _, _, val_suites = load_train_and_val()

    # Exact models to evaluate under unified protocol (exact, jitter, loose15, loose30, point1 + Boundary IoU)
    schedule = [
        ("E0", CKPT_E3, 0.0),
        ("WiSE_E3_a0.2", CKPT_E3, 0.2),
        ("WiSE_E3_a0.4", CKPT_E3, 0.4),
        ("WiSE_E3_a0.6", CKPT_E3, 0.6),
        ("WiSE_E3_a0.8", CKPT_E3, 0.8),
        ("E3", CKPT_E3, 1.0),
        ("E4_sealed", CKPT_E4_SEALED, 1.0),
        ("E4_loose", CKPT_E4_LOOSE, 1.0),
        ("Pure_loose", CKPT_PURE_LOOSE, 1.0),
    ]

    summary_path = out_dir / "summary.json"
    all_summaries = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    t0 = time.perf_counter()
    for label, ckpt, alpha in schedule:
        if label in all_summaries and (out_dir / f"{label}_per_sample.csv").is_file():
            print(f"SKIP {label} (already completed)", flush=True)
            continue
        step_t0 = time.perf_counter()
        model = load_wise_ft_model(BASE_CKPT, ckpt, alpha, device)
        predictor = SamPredictor(model.sam)
        summary, rows = evaluate_predictor_on_val(
            predictor, val_suites, label, include_point=True, include_boundary=True
        )
        summary["elapsed_sec"] = round(time.perf_counter() - step_t0, 2)
        summary["alpha"] = alpha
        summary["checkpoint"] = str(ckpt) if alpha > 0 else str(BASE_CKPT)
        all_summaries[label] = summary
        write_csv(out_dir / f"{label}_per_sample.csv", rows)
        write_json(out_dir / "summary.json", all_summaries)

        kj = summary["Kvasir/jitter"]["dice_pct"]
        kl30 = summary["Kvasir/loose30"]["dice_pct"]
        kp1 = summary["Kvasir/point1"]["dice_pct"]
        cj = summary["COCO/jitter"]["iou_pct"]
        cp1 = summary["COCO/point1"]["iou_pct"]
        kb = summary["Kvasir/jitter"]["boundary_iou_pct"]
        print(
            f"DONE {label:14s} | Kvasir jitter={kj:.2f}% (BIoU={kb:.2f}%) loose30={kl30:.2f}% pt1={kp1:.2f}% "
            f"| COCO jitter={cj:.2f}% pt1={cp1:.2f}% | {summary['elapsed_sec']}s",
            flush=True,
        )
        del predictor, model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"ALL STAGE 1 COMPLETE in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
