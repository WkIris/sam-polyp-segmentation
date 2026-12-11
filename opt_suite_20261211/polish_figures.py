"""Regenerate polished, zero-overlap 300-DPI publication figures from downloaded Stage 1-5 JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(r"d:\Code_school\cv\pj\exports\opt_suite_20261211")
OUT = ROOT / "stage5_ood_and_figures"


def main() -> None:
    s1 = json.loads((ROOT / "stage1_wise_ft/summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "stage2_domain_moe/summary.json").read_text(encoding="utf-8"))
    s3_ep3 = json.loads((ROOT / "stage3_distill/history.json").read_text(encoding="utf-8"))[-1]["metrics"]
    s4_hist = json.loads((ROOT / "stage4_conv_lora/history.json").read_text(encoding="utf-8"))
    s4_best = max(s4_hist, key=lambda h: h["metrics"]["Kvasir/jitter"]["dice_pct"])["metrics"]
    ood = json.loads((OUT / "ood_summary.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # --- Fig 1: WiSE-FT Pareto Curve + Clean Non-Overlapping Callouts ---
    fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=300)
    wise_keys = ["E0", "WiSE_E3_a0.2", "WiSE_E3_a0.4", "WiSE_E3_a0.6", "WiSE_E3_a0.8", "E3"]
    wise_alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    xs = [s1[k]["COCO/jitter"]["iou_pct"] for k in wise_keys]
    ys = [s1[k]["Kvasir/jitter"]["dice_pct"] for k in wise_keys]

    ax.plot(xs, ys, "-o", color="#4A6FA5", lw=2.4, ms=7, zorder=3, label="WiSE-FT Static Interpolation (E0 ↔ E3)")
    alpha_offsets = {
        0.0: (-12, -16),
        0.2: (8, -6),
        0.4: (8, -14),
        0.6: (0, -16),
        0.8: (0, -16),
        1.0: (-8, -16),
    }
    for x, y, a in zip(xs, ys, wise_alphas):
        lbl = "E0 (α=0)" if a == 0 else ("E3 (α=1)" if a == 1 else f"α={a:.1f}")
        ax.annotate(lbl, (x, y), xytext=alpha_offsets[a], textcoords="offset points", fontsize=9.5, color="#2B4366")

    # Four key operating points with non-overlapping arrow callouts
    callouts = [
        (
            "E4-Replay (Supervised)",
            s1["E4_sealed"]["COCO/jitter"]["iou_pct"],
            s1["E4_sealed"]["Kvasir/jitter"]["dice_pct"],
            (68.2, 95.3), "#E67E22", "s", 9,
        ),
        (
            "E4-Loose (Replay+Loose)",
            s1["E4_loose"]["COCO/jitter"]["iou_pct"],
            s1["E4_loose"]["Kvasir/jitter"]["dice_pct"],
            (68.5, 90.0), "#D35400", "D", 8.5,
        ),
        (
            "E4-Distill (Label-Free KD)",
            s3_ep3["COCO/jitter"]["iou_pct"],
            s3_ep3["Kvasir/jitter"]["dice_pct"],
            (72.6, 95.3), "#27AE60", "^", 9.5,
        ),
        (
            "Domain-MoE (Ours, Zero-Forget)",
            s2["MoE_PatchHard_E4Loose"]["COCO/jitter"]["iou_pct"],
            s2["MoE_PatchHard_E4Loose"]["Kvasir/jitter"]["dice_pct"],
            (73.4, 91.2), "#C0392B", "*", 15,
        ),
    ]
    for name, px, py, text_xy, color, marker, ms in callouts:
        ax.scatter([px], [py], c=color, marker=marker, s=ms**2, zorder=7, label=name, edgecolors="white", linewidths=0.8)
        short = name.split(" (")[0]
        ax.annotate(
            f"{short}\n({px:.2f}%, {py:.2f}%)",
            xy=(px, py),
            xytext=text_xy,
            fontsize=8.8,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=0.9, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.2, shrinkA=4, shrinkB=5),
            zorder=8,
        )

    ax.set_xlim(58.8, 77.6)
    ax.set_ylim(78.0, 96.8)
    ax.set_xlabel("General Capability Retention: COCO Val Coarse-Box IoU (%)", fontweight="bold")
    ax.set_ylabel("Polyp Specialist Performance: Kvasir Val Coarse-Box Dice (%)", fontweight="bold")
    ax.set_title("Specialist-Generalist Trade-off: Breaking the WiSE-FT Pareto Frontier", fontweight="bold", pad=12)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.95, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_pareto_wise_ft_vs_moe.png", dpi=300)
    plt.close(fig)

    # --- Fig 2: Comprehensive Validation Comparison (Legend on Top, Zero Overlap) ---
    fig, ax = plt.subplots(figsize=(11.0, 5.8), dpi=300)
    methods = [
        ("E0\n(Original)", s1["E0"]),
        ("E3\n(Polyp LoRA)", s1["E3"]),
        ("Conv-LoRA\n(ICLR 2024)", s4_best),
        ("E4-Replay\n(B Sealed)", s1["E4_sealed"]),
        ("E4-Loose\n(Replay+Loose)", s1["E4_loose"]),
        ("E4-Distill\n(Label-Free)", s3_ep3),
        ("Domain-MoE\n(EmbHard+Loose)", s2["MoE_EmbHard_E4Loose"]),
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
            ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in methods], fontsize=9.5)
    ax.set_ylim(20, 104)
    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Comprehensive Validation Comparison: Specialist Accuracy, Loose-Box & Hidden Point-Prompt Forgetting", fontweight="bold", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=4, frameon=False, fontsize=9.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_comprehensive_comparison.png", dpi=300)
    plt.close(fig)

    # --- Fig 3: Cross-Hospital Zero-Shot OOD Generalization (Legend on Top) ---
    ds_names = list(next(iter(ood["models"].values())).keys())
    fig, ax = plt.subplots(figsize=(10.2, 5.5), dpi=300)
    m_order = ["E0", "E3", "ConvLoRA", "E4_sealed", "E4_loose", "E4_distill"]
    m_labels = {
        "E0": "E0 (Original)", "E3": "E3 (LoRA)", "ConvLoRA": "Conv-LoRA (ICLR'24)",
        "E4_sealed": "E4-Replay", "E4_loose": "E4-Loose", "E4_distill": "E4-Distill (Label-Free)",
    }
    colors = {"E0": "#7F8C8D", "E3": "#2980B9", "ConvLoRA": "#8E44AD", "E4_sealed": "#E67E22", "E4_loose": "#D35400", "E4_distill": "#27AE60"}
    x = np.arange(len(ds_names))
    w = 0.78 / len(m_order)
    for idx, m_name in enumerate(m_order):
        vals = [ood["models"][m_name][ds]["jitter"]["dice_pct"] for ds in ds_names]
        bars = ax.bar(x + (idx - (len(m_order) - 1) / 2) * w, vals, w, label=m_labels[m_name], color=colors[m_name])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n(n={ood['models']['E0'][d]['jitter']['n']})" for d in ds_names], fontsize=10, fontweight="bold")
    ax.set_ylim(75, 96)
    ax.set_ylabel("Zero-Shot Coarse-Box Dice (%)", fontweight="bold")
    ax.set_title("Cross-Hospital Zero-Shot OOD Generalization (Trained Only on Kvasir-SEG)", fontweight="bold", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False, fontsize=9.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_ood_cross_hospital.png", dpi=300)
    plt.close(fig)

    # --- Fig 4: OOD Router Generalization (PatchGate vs EmbGate) & OOD +30% Loose-Box Robustness ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0), dpi=300)

    # Left panel: Router Recall across In-Domain + 3 Unseen Hospitals
    r_labels = ["Kvasir Val\n(In-Domain)", "CVC-ClinicDB\n(OOD, n=123)", "CVC-ColonDB\n(OOD, n=76)", "ETIS-Larib\n(OOD, n=196)"]
    patch_rec = [
        s2["router_audit"]["PatchGate_single_pass"]["kvasir_acc_pct"],
        ood["router_ood"]["CVC-ClinicDB"]["patch_gate_polyp_recall_pct"],
        ood["router_ood"]["CVC-ColonDB"]["patch_gate_polyp_recall_pct"],
        ood["router_ood"]["ETIS-LaribPolypDB"]["patch_gate_polyp_recall_pct"],
    ]
    emb_rec = [
        s2["router_audit"]["EmbGate_semantic"]["kvasir_acc_pct"],
        ood["router_ood"]["CVC-ClinicDB"]["emb_gate_polyp_recall_pct"],
        ood["router_ood"]["CVC-ColonDB"]["emb_gate_polyp_recall_pct"],
        ood["router_ood"]["ETIS-LaribPolypDB"]["emb_gate_polyp_recall_pct"],
    ]
    xr = np.arange(len(r_labels))
    b1 = ax1.bar(xr - 0.18, patch_rec, 0.34, label="PatchGate (Shallow, 152K)", color="#E74C3C", alpha=0.88)
    b2 = ax1.bar(xr + 0.18, emb_rec, 0.34, label="EmbGate (Semantic ViT, 50K)", color="#1E8449", alpha=0.92)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(xr)
    ax1.set_xticklabels(r_labels, fontsize=9)
    ax1.set_ylim(40, 110)
    ax1.set_ylabel("Polyp Domain Routing Recall (%)", fontweight="bold")
    ax1.set_title("(a) OOD Domain Router Robustness (COCO Spec. = 99.0%)", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)

    # Right panel: OOD +30% Loose-Box Dice across 3 Unseen Hospitals
    l_models = ["E0", "E4_sealed", "E4_distill", "E4_loose"]
    l_names = {"E0": "E0 (Original)", "E4_sealed": "E4-Replay", "E4_distill": "E4-Distill (Label-Free)", "E4_loose": "E4-Loose / MoE (Ours)"}
    l_cols = {"E0": "#7F8C8D", "E4_sealed": "#E67E22", "E4_distill": "#27AE60", "E4_loose": "#C0392B"}
    xl = np.arange(len(ds_names))
    wl = 0.19
    for idx, mn in enumerate(l_models):
        vals = [ood["models"][mn][ds]["loose30"]["dice_pct"] for ds in ds_names]
        bars = ax2.bar(xl + (idx - 1.5) * wl, vals, wl, label=l_names[mn], color=l_cols[mn], alpha=0.92)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax2.set_xticks(xl)
    ax2.set_xticklabels(ds_names, fontsize=9.5, fontweight="bold")
    ax2.set_ylim(45, 92)
    ax2.set_ylabel("Zero-Shot +30% Loose-Box Dice (%)", fontweight="bold")
    ax2.set_title("(b) Cross-Hospital +30% Oversized-Box Robustness", fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig4_ood_router_and_loose30.png", dpi=300)
    plt.close(fig)
    print("Polished all 4 figures cleanly!")


if __name__ == "__main__":
    main()
