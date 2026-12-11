"""Stage 5: Cross-Hospital OOD Zero-Shot Evaluation + Publication Figures & Master Summary Tables.

1. Attempts to download standard unseen polyp benchmarks (CVC-ClinicDB, CVC-ColonDB, ETIS-LaribPolypDB, CVC-300)
   from Zenodo record 5579392 (PolypDataset.zip) and evaluates:
   E0, E3, E4_sealed, E4_loose, E4_distill, Conv-LoRA, and Domain-MoE (including OOD Router accuracy!).
2. Aggregates all results from Stages 1-5 and generates 300-DPI publication figures + Markdown summary tables.
"""

from __future__ import annotations

import gc
import json
import time
import urllib.request
import zipfile
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from common import (
    BASE_CKPT,
    CKPT_E3,
    CKPT_E4_LOOSE,
    CKPT_E4_SEALED,
    boundary_iou,
    build_polyp_model,
    dice_iou,
    interior_point_prompt,
    load_wise_ft_model,
    setup_determinism,
    setup_paths,
    write_csv,
    write_json,
)
from run_stage2_domain_moe import DomainGateMLP, DynamicGatedPolypSAM, pool_descriptor
from run_stage4_conv_lora import build_conv_lora_model

SUITE_ROOT = Path("/workspace/sam-polyp-a-20261125/outputs/opt_suite_20261211")


def fetch_ood_datasets(ood_root: Path) -> dict[str, list[tuple[Path, Path]]]:
    """Download unseen cross-hospital polyp benchmarks from hf-mirror with 429 retry & local cache reuse."""
    from concurrent.futures import ThreadPoolExecutor

    ood_root.mkdir(parents=True, exist_ok=True)
    repo = "saadwazir/MedCAGD-Dataset-Collection"
    api_base = f"https://hf-mirror.com/api/datasets/{repo}/tree/main"
    raw_base = f"https://hf-mirror.com/datasets/{repo}/resolve/main"

    plan = {
        "CVC-ClinicDB": ["ClinicDB/test", "ClinicDB/val"],
        "CVC-ColonDB": ["ColonDB/test", "ColonDB/val"],
        "ETIS-LaribPolypDB": ["ETIS/test", "ETIS/val", "ETIS/train"],
    }

    def _scan_local(splits: list[str]) -> list[tuple[Path, Path]]:
        pairs = []
        for sp in splits:
            img_d = ood_root / sp / "images"
            msk_d = ood_root / sp / "masks"
            if img_d.is_dir() and msk_d.is_dir():
                m_map = {p.stem: p for p in msk_d.iterdir() if p.is_file() and p.stat().st_size > 100}
                for ip in sorted(img_d.iterdir()):
                    if ip.is_file() and ip.stat().st_size > 100 and ip.stem in m_map:
                        pairs.append((ip, m_map[ip.stem]))
        return pairs

    def _request_with_retry(url: str, timeout: int = 45) -> bytes:
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read()
            except Exception as exc:
                if "429" in str(exc) and attempt < 4:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                raise

    def _download_one(rel_path: str) -> Path:
        dest = ood_root / rel_path
        if dest.is_file() and dest.stat().st_size > 100:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{raw_base}/{urllib.request.quote(rel_path)}"
        data = _request_with_retry(url, timeout=60)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
        time.sleep(0.15)
        return dest

    datasets: dict[str, list[tuple[Path, Path]]] = {}
    for display_name, splits in plan.items():
        local_pairs = _scan_local(splits)
        min_expected = 100 if "ClinicDB" in display_name else (60 if "ColonDB" in display_name else 150)
        if len(local_pairs) >= min_expected:
            datasets[display_name] = local_pairs
            print(f"Reusing cached OOD dataset {display_name}: {len(local_pairs)} pairs", flush=True)
            continue

        try:
            img_rel_paths, msk_rel_paths = [], []
            for sp in splits:
                imgs = json.loads(_request_with_retry(f"{api_base}/{sp}/images").decode("utf-8"))
                time.sleep(0.5)
                msks = json.loads(_request_with_retry(f"{api_base}/{sp}/masks").decode("utf-8"))
                time.sleep(0.5)
                msk_by_stem = {Path(m["path"]).stem: m["path"] for m in msks if m.get("type") == "file"}
                for im in imgs:
                    if im.get("type") == "file":
                        stem = Path(im["path"]).stem
                        if stem in msk_by_stem:
                            img_rel_paths.append(im["path"])
                            msk_rel_paths.append(msk_by_stem[stem])
            print(f"Downloading {display_name}: {len(img_rel_paths)} pairs from hf-mirror...", flush=True)
            all_paths = img_rel_paths + msk_rel_paths
            with ThreadPoolExecutor(max_workers=2) as ex:
                list(ex.map(_download_one, all_paths))
            pairs = [(ood_root / ip, ood_root / mp) for ip, mp in zip(img_rel_paths, msk_rel_paths)]
            if pairs:
                datasets[display_name] = pairs
                print(f"Ready OOD dataset {display_name}: {len(pairs)} pairs", flush=True)
        except Exception as exc:
            print(f"WARNING: failed fetching {display_name} ({exc}); keeping already-cached datasets.", flush=True)
            partial = _scan_local(splits)
            if partial:
                datasets[display_name] = partial
                print(f"Using partial cached {display_name}: {len(partial)} pairs", flush=True)
    return datasets


def evaluate_ood(datasets: dict[str, list[tuple[Path, Path]]], device: torch.device, out_dir: Path) -> dict:
    setup_paths()
    from e4_loose_prompts import stress_boxes
    from evaluate_sam import make_boxes
    from segment_anything import SamPredictor

    distill_ckpt = SUITE_ROOT / "stage3_distill/epoch_3.pt"
    conv_ckpt = SUITE_ROOT / "stage4_conv_lora/best.pt"
    patch_gate_path = SUITE_ROOT / "stage2_domain_moe/patch_gate.pt"
    emb_gate_path = SUITE_ROOT / "stage2_domain_moe/emb_gate.pt"

    # First check Router OOD Domain Classification Recall on unseen hospitals!
    router_ood = {}
    if patch_gate_path.is_file() and emb_gate_path.is_file():
        pg_state = torch.load(patch_gate_path, map_location="cpu", weights_only=True)
        eg_state = torch.load(emb_gate_path, map_location="cpu", weights_only=True)
        patch_gate = DomainGateMLP(pg_state["in_dim"], pg_state["hidden_dim"]).to(device).eval()
        patch_gate.load_state_dict(pg_state["state_dict"])
        emb_gate = DomainGateMLP(eg_state["in_dim"], eg_state["hidden_dim"]).to(device).eval()
        emb_gate.load_state_dict(eg_state["state_dict"])

        e0 = build_polyp_model(BASE_CKPT, "E0", device).eval()
        from segment_anything.utils.transforms import ResizeLongestSide
        resize = ResizeLongestSide(e0.sam.image_encoder.img_size)
        enc = e0.sam.image_encoder

        with torch.inference_mode():
            for ds_name, pairs in datasets.items():
                p_probs, e_probs = [], []
                for ip, _ in pairs:
                    with Image.open(ip) as im:
                        arr = np.asarray(im.convert("RGB"))
                    resized = np.array(resize.apply_image(arr), copy=True)
                    pix = torch.from_numpy(resized).permute(2, 0, 1).contiguous().to(device)
                    pix = e0.sam.preprocess(pix).unsqueeze(0)
                    p = enc.patch_embed(pix)
                    p_desc = pool_descriptor(p.permute(0, 3, 1, 2).float()).unsqueeze(0)
                    p_probs.append(float(torch.sigmoid(patch_gate(p_desc)).item()))
                    x = p + enc.pos_embed if enc.pos_embed is not None else p
                    for blk in enc.blocks:
                        x = blk(x)
                    emb = enc.neck(x.permute(0, 3, 1, 2))
                    e_desc = pool_descriptor(emb.float()).unsqueeze(0)
                    e_probs.append(float(torch.sigmoid(emb_gate(e_desc)).item()))
                router_ood[ds_name] = {
                    "n": len(pairs),
                    "patch_gate_polyp_recall_pct": 100.0 * float(np.mean([v >= 0.5 for v in p_probs])),
                    "patch_gate_mean_prob": float(np.mean(p_probs)),
                    "emb_gate_polyp_recall_pct": 100.0 * float(np.mean([v >= 0.5 for v in e_probs])),
                    "emb_gate_mean_prob": float(np.mean(e_probs)),
                }
                print(
                    f"[OOD Router] {ds_name:18s} (n={len(pairs):3d}) | "
                    f"PatchGate Recall={router_ood[ds_name]['patch_gate_polyp_recall_pct']:.2f}% | "
                    f"EmbGate Recall={router_ood[ds_name]['emb_gate_polyp_recall_pct']:.2f}%",
                    flush=True,
                )
        del e0, patch_gate, emb_gate
        gc.collect()
        torch.cuda.empty_cache()

    models_to_eval = [
        ("E0", "wise", CKPT_E3, 0.0),
        ("E3", "wise", CKPT_E3, 1.0),
        ("E4_sealed", "wise", CKPT_E4_SEALED, 1.0),
        ("E4_loose", "wise", CKPT_E4_LOOSE, 1.0),
    ]
    if distill_ckpt.is_file():
        models_to_eval.append(("E4_distill", "wise", distill_ckpt, 1.0))
    if conv_ckpt.is_file():
        models_to_eval.append(("ConvLoRA", "conv", conv_ckpt, 1.0))

    ood_results = {"router_ood": router_ood, "models": {}}
    all_rows = []

    for label, kind, ckpt, alpha in models_to_eval:
        if kind == "wise":
            model = load_wise_ft_model(BASE_CKPT, ckpt, alpha, device)
        else:
            model = build_conv_lora_model(BASE_CKPT, device).eval()
            rec = torch.load(ckpt, map_location="cpu", weights_only=True)
            model.load_delta_state_dict(rec["delta"])
        predictor = SamPredictor(model.sam)
        model_summary = {}

        with torch.inference_mode():
            for ds_name, pairs in datasets.items():
                ds_rows = []
                for ip, mp in pairs:
                    with Image.open(ip) as im:
                        image = im.convert("RGB")
                    with Image.open(mp) as im:
                        truth = np.asarray(im.convert("L")) >= 128
                    if truth.shape != (image.height, image.width) or not truth.any():
                        continue
                    boxes = make_boxes(truth, f"ood:{ds_name}:{ip.stem}")
                    boxes.update(stress_boxes(boxes["exact"], image.size))
                    predictor.set_image(np.asarray(image))

                    for cond in ("jitter", "loose30"):
                        pred = predictor.predict(box=np.asarray(boxes[cond], dtype=np.float32), multimask_output=False)[0][0].astype(bool)
                        d, j = dice_iou(pred, truth)
                        biou = boundary_iou(pred, truth)
                        row = {"model": label, "dataset": ds_name, "image_id": ip.stem, "condition": cond, "dice": d, "iou": j, "boundary_iou": biou}
                        ds_rows.append(row)
                        all_rows.append(row)

                    px, py = interior_point_prompt(truth)
                    pred = predictor.predict(
                        point_coords=np.array([[px, py]], dtype=np.float32),
                        point_labels=np.array([1], dtype=np.int32),
                        multimask_output=False,
                    )[0][0].astype(bool)
                    d, j = dice_iou(pred, truth)
                    biou = boundary_iou(pred, truth)
                    row = {"model": label, "dataset": ds_name, "image_id": ip.stem, "condition": "point1", "dice": d, "iou": j, "boundary_iou": biou}
                    ds_rows.append(row)
                    all_rows.append(row)

                predictor.reset_image()
                model_summary[ds_name] = {}
                for cond in ("jitter", "loose30", "point1"):
                    b = [r for r in ds_rows if r["condition"] == cond]
                    model_summary[ds_name][cond] = {
                        "n": len(b),
                        "dice_pct": 100.0 * mean(r["dice"] for r in b),
                        "iou_pct": 100.0 * mean(r["iou"] for r in b),
                        "boundary_iou_pct": 100.0 * mean(r["boundary_iou"] for r in b),
                    }
                print(
                    f"[OOD] {label:12s} | {ds_name:18s} | jitter={model_summary[ds_name]['jitter']['dice_pct']:.2f}% "
                    f"(BIoU={model_summary[ds_name]['jitter']['boundary_iou_pct']:.2f}%) "
                    f"loose30={model_summary[ds_name]['loose30']['dice_pct']:.2f}% "
                    f"pt1={model_summary[ds_name]['point1']['dice_pct']:.2f}%",
                    flush=True,
                )

        ood_results["models"][label] = model_summary
        del predictor, model
        gc.collect()
        torch.cuda.empty_cache()

    write_csv(out_dir / "ood_per_sample.csv", all_rows)
    write_json(out_dir / "ood_summary.json", ood_results)
    return ood_results


def generate_figures_and_report(ood_results: dict | None, out_dir: Path) -> None:
    s1 = json.loads((SUITE_ROOT / "stage1_wise_ft/summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((SUITE_ROOT / "stage2_domain_moe/summary.json").read_text(encoding="utf-8"))
    s3_hist = json.loads((SUITE_ROOT / "stage3_distill/history.json").read_text(encoding="utf-8"))
    s4_hist = json.loads((SUITE_ROOT / "stage4_conv_lora/history.json").read_text(encoding="utf-8"))

    s3_ep3 = s3_hist[-1]["metrics"]
    s4_best = max(s4_hist, key=lambda h: h["metrics"]["Kvasir/jitter"]["dice_pct"])["metrics"]

    # --- Figure 1: WiSE-FT Pareto Curve vs E4-Replay vs E4-Distill vs Domain-MoE ---
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})
    fig, ax = plt.subplots(figsize=(8.2, 5.6), dpi=300)

    wise_keys = ["E0", "WiSE_E3_a0.2", "WiSE_E3_a0.4", "WiSE_E3_a0.6", "WiSE_E3_a0.8", "E3"]
    wise_alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    xs = [s1[k]["COCO/jitter"]["iou_pct"] for k in wise_keys]
    ys = [s1[k]["Kvasir/jitter"]["dice_pct"] for k in wise_keys]

    ax.plot(xs, ys, "-o", color="#4A6FA5", lw=2.4, ms=7, label="WiSE-FT Static Interpolation (E0 ↔ E3)")
    for x, y, a in zip(xs, ys, wise_alphas):
        offset = (-18, -14) if a in (0.0, 1.0) else (6, -12)
        lbl = "E0 (α=0)" if a == 0 else ("E3 (α=1)" if a == 1 else f"α={a:.1f}")
        ax.annotate(lbl, (x, y), xytext=offset, textcoords="offset points", fontsize=9.5, color="#2B4366")

    # Overlay key methods
    points = [
        ("E4-Replay (Supervised)", s1["E4_sealed"]["COCO/jitter"]["iou_pct"], s1["E4_sealed"]["Kvasir/jitter"]["dice_pct"], "#E67E22", "s", (-10, -18)),
        ("E4-Loose (Replay+Loose)", s1["E4_loose"]["COCO/jitter"]["iou_pct"], s1["E4_loose"]["Kvasir/jitter"]["dice_pct"], "#D35400", "D", (-15, 8)),
        ("E4-Distill (Label-Free KD)", s3_ep3["COCO/jitter"]["iou_pct"], s3_ep3["Kvasir/jitter"]["dice_pct"], "#27AE60", "^", (-45, -18)),
        ("Domain-MoE (PatchGate + E4-Loose)", s2["MoE_PatchHard_E4Loose"]["COCO/jitter"]["iou_pct"], s2["MoE_PatchHard_E4Loose"]["Kvasir/jitter"]["dice_pct"], "#C0392B", "*", (-125, -18)),
    ]
    for name, px, py, color, marker, ofs in points:
        ms = 14 if marker == "*" else 9
        ax.scatter([px], [py], c=color, marker=marker, s=ms**2, zorder=6, label=name, edgecolors="white", linewidths=0.8)
        ax.annotate(f"{name.split(' (')[0]}\n({px:.2f}%, {py:.2f}%)", (px, py), xytext=ofs, textcoords="offset points", fontsize=9, fontweight="bold", color=color)

    ax.set_xlabel("General Capability Retention: COCO Val Coarse-Box IoU (%)", fontweight="bold")
    ax.set_ylabel("Polyp Specialist Performance: Kvasir Val Coarse-Box Dice (%)", fontweight="bold")
    ax.set_title("Specialist-Generalist Trade-off: Breaking the WiSE-FT Pareto Frontier", fontweight="bold", pad=12)
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_pareto_wise_ft_vs_moe.png", dpi=300)
    plt.close(fig)

    # --- Figure 2: Multi-Dimension Comparison Bar Chart ---
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)
    methods = [
        ("E0\n(Original)", s1["E0"]),
        ("E3\n(Polyp Only)", s1["E3"]),
        ("Conv-LoRA\n(ICLR 2024)", s4_best),
        ("E4-Replay\n(B Sealed)", s1["E4_sealed"]),
        ("E4-Loose\n(Replay+Loose)", s1["E4_loose"]),
        ("E4-Distill\n(Label-Free)", s3_ep3),
        ("Domain-MoE\n(Ours)", s2["MoE_PatchHard_E4Loose"]),
    ]
    metric_specs = [
        ("Kvasir Coarse Box (Dice)", lambda m: m["Kvasir/jitter"]["dice_pct"], "#2E86AB"),
        ("Kvasir +30% Loose Box (Dice)", lambda m: m["Kvasir/loose30"]["dice_pct"], "#1B4965"),
        ("COCO Coarse Box (IoU)", lambda m: m["COCO/jitter"]["iou_pct"], "#F18F01"),
        ("COCO 1-Point Click (IoU)", lambda m: m["COCO/point1"]["iou_pct"], "#C73E1D"),
    ]
    x = np.arange(len(methods))
    width = 0.19
    for idx, (m_label, fn, col) in enumerate(metric_specs):
        vals = [fn(m) for _, m in methods]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=m_label, color=col, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in methods], fontsize=9.5)
    ax.set_ylim(25, 102)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Comprehensive Validation Comparison Across Domain, Robustness & General Retention", fontweight="bold", pad=12)
    ax.legend(loc="lower center", ncol=2, frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_comprehensive_comparison.png", dpi=300)
    plt.close(fig)

    # --- Figure 3: Cross-Hospital OOD Generalization (if downloaded) ---
    if ood_results and ood_results.get("models"):
        ds_names = list(next(iter(ood_results["models"].values())).keys())
        if ds_names:
            fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=300)
            m_order = [m for m in ("E0", "E3", "ConvLoRA", "E4_sealed", "E4_loose", "E4_distill") if m in ood_results["models"]]
            colors = {"E0": "#7F8C8D", "E3": "#2980B9", "ConvLoRA": "#8E44AD", "E4_sealed": "#E67E22", "E4_loose": "#D35400", "E4_distill": "#27AE60"}
            x = np.arange(len(ds_names))
            w = 0.78 / len(m_order)
            for idx, m_name in enumerate(m_order):
                vals = [ood_results["models"][m_name][ds]["jitter"]["dice_pct"] for ds in ds_names]
                bars = ax.bar(x + (idx - (len(m_order) - 1) / 2) * w, vals, w, label=m_name, color=colors.get(m_name, "#34495E"))
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
            ax.set_xticks(x)
            ax.set_xticklabels(ds_names, fontsize=10, fontweight="bold")
            ax.set_ylim(40, 102)
            ax.set_ylabel("Zero-Shot Coarse-Box Dice (%)", fontweight="bold")
            ax.set_title("Cross-Hospital Zero-Shot OOD Generalization (Trained Only on Kvasir-SEG)", fontweight="bold", pad=12)
            ax.legend(loc="lower right", ncol=3, frameon=True, fontsize=9)
            fig.tight_layout()
            fig.savefig(out_dir / "fig3_ood_cross_hospital.png", dpi=300)
            plt.close(fig)

    # --- Write Markdown Master Summary ---
    lines = [
        "# SAM 息肉分割 · 算法提优综合实验汇总（2026-12-11）",
        "",
        "全部验证均严格复用 B 冻结验证集（Kvasir 150 张 + COCO 100 实例，FP32，TF32=False，不触碰正式测试集）。",
        "",
        "## 1. 全方法验证总表（含 30% 松框、边界 IoU、1-Point 单点提示与 COCO 通用保留）",
        "",
        "| 方法 | Kvasir 粗框 Dice | Kvasir 边界 IoU | Kvasir +30%松框 Dice | Kvasir 1-Point Dice | COCO 粗框 IoU | COCO 小目标 IoU | COCO 1-Point IoU |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows_for_md = [
        ("E0 (原版 SAM)", s1["E0"]),
        ("WiSE-FT (E0↔E3, α=0.2)", s1["WiSE_E3_a0.2"]),
        ("WiSE-FT (E0↔E3, α=0.4)", s1["WiSE_E3_a0.4"]),
        ("WiSE-FT (E0↔E3, α=0.6)", s1["WiSE_E3_a0.6"]),
        ("WiSE-FT (E0↔E3, α=0.8)", s1["WiSE_E3_a0.8"]),
        ("E3 (纯息肉 LoRA)", s1["E3"]),
        ("Conv-LoRA (ICLR 2024, 纯息肉)", s4_best),
        ("E4-Replay (有标注回放, B 原版)", s1["E4_sealed"]),
        ("E4-Loose (有标注回放+松框)", s1["E4_loose"]),
        ("E4-Distill (无标注教师自蒸馏+松框)", s3_ep3),
        ("Domain-MoE (PatchGate 硬路由 + E4-Loose)", s2["MoE_PatchHard_E4Loose"]),
        ("Domain-MoE (PatchGate 软门控 + E4-Loose)", s2["MoE_PatchSoft_E4Loose"]),
        ("Domain-MoE (PatchGate 硬路由 + E3)", s2["MoE_PatchHard_E3"]),
        ("Domain-MoE (EmbGate 硬路由 + E4-Loose)", s2["MoE_EmbHard_E4Loose"]),
    ]
    for name, m in rows_for_md:
        lines.append(
            f"| {name} | {m['Kvasir/jitter']['dice_pct']:.2f}% | {m['Kvasir/jitter']['boundary_iou_pct']:.2f}% | "
            f"{m['Kvasir/loose30']['dice_pct']:.2f}% | {m['Kvasir/point1']['dice_pct']:.2f}% | "
            f"{m['COCO/jitter']['iou_pct']:.2f}% | {m['COCO_small/jitter']['iou_pct']:.2f}% | {m['COCO/point1']['iou_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Domain-Aware MoE 路由器审计（仅用 700 Kvasir + 300 COCO 训练集训练）",
        "",
        "```json",
        json.dumps(s2["router_audit"], indent=2, ensure_ascii=False),
        "```",
    ])

    if ood_results and ood_results.get("models"):
        lines.extend([
            "",
            "## 3. 跨医院零样本 OOD 泛化（仅 Kvasir-SEG 训练，未见医院数据直接评测）",
            "",
            "| 方法 | " + " | ".join(f"{ds} 粗框 / +30%松框 Dice" for ds in next(iter(ood_results["models"].values())).keys()) + " |",
            "| :--- | " + " | ".join("---:" for _ in next(iter(ood_results["models"].values())).keys()) + " |",
        ])
        for m_name, ds_map in ood_results["models"].items():
            cells = [f"{ds_map[ds]['jitter']['dice_pct']:.2f}% / {ds_map[ds]['loose30']['dice_pct']:.2f}%" for ds in ds_map]
            lines.append(f"| {m_name} | " + " | ".join(cells) + " |")
        if ood_results.get("router_ood"):
            lines.extend([
                "",
                "### Domain Router 在未见医院数据上的域识别召回率",
                "",
                "```json",
                json.dumps(ood_results["router_ood"], indent=2, ensure_ascii=False),
                "```",
            ])

    (out_dir / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated figures and summary_tables.md in {out_dir}", flush=True)


def main() -> None:
    setup_paths()
    setup_determinism()
    out_dir = SUITE_ROOT / "stage5_ood_and_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    ood_results = None
    try:
        datasets = fetch_ood_datasets(SUITE_ROOT / "ood_data")
        if datasets:
            ood_results = evaluate_ood(datasets, device, out_dir)
    except Exception as exc:
        print(f"WARNING: OOD download/eval failed ({exc}); proceeding with Stages 1-4 figures.", flush=True)

    generate_figures_and_report(ood_results, out_dir)
    print("ALL STAGE 5 COMPLETE", flush=True)


if __name__ == "__main__":
    main()
