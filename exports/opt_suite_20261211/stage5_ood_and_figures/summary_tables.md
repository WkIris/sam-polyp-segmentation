# SAM 息肉分割 · 算法提优综合实验汇总（2026-12-11）

全部验证均严格复用 B 冻结验证集（Kvasir 150 张 + COCO 100 实例，FP32，TF32=False，不触碰正式测试集）。

## 1. 全方法验证总表（含 30% 松框、边界 IoU、1-Point 单点提示与 COCO 通用保留）

| 方法 | Kvasir 粗框 Dice | Kvasir 边界 IoU | Kvasir +30%松框 Dice | Kvasir 1-Point Dice | COCO 粗框 IoU | COCO 小目标 IoU | COCO 1-Point IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 (原版 SAM) | 79.22% | 43.75% | 47.15% | 68.65% | 74.74% | 76.15% | 54.19% |
| WiSE-FT (E0↔E3, α=0.2) | 88.74% | 56.56% | 75.56% | 74.51% | 75.74% | 73.70% | 53.80% |
| WiSE-FT (E0↔E3, α=0.4) | 91.99% | 62.27% | 83.64% | 83.92% | 72.72% | 68.39% | 43.85% |
| WiSE-FT (E0↔E3, α=0.6) | 92.75% | 64.40% | 86.44% | 85.25% | 67.71% | 61.10% | 33.81% |
| WiSE-FT (E0↔E3, α=0.8) | 93.27% | 65.77% | 87.41% | 86.34% | 64.45% | 55.66% | 31.34% |
| E3 (纯息肉 LoRA) | 93.35% | 65.81% | 87.82% | 84.34% | 59.93% | 49.07% | 27.21% |
| Conv-LoRA (ICLR 2024, 纯息肉) | 93.29% | 66.96% | 85.10% | 87.62% | 67.00% | 59.52% | 37.28% |
| E4-Replay (有标注回放, B 原版) | 93.76% | 66.83% | 87.74% | 67.13% | 72.57% | 69.50% | 44.25% |
| E4-Loose (有标注回放+松框) | 93.50% | 66.63% | 89.20% | 70.21% | 72.94% | 69.42% | 43.93% |
| E4-Distill (无标注教师自蒸馏+松框) | 93.60% | 66.27% | 88.38% | 63.60% | 73.16% | 70.53% | 47.12% |
| Domain-MoE (PatchGate 硬路由 + E4-Loose) | 93.50% | 66.63% | 89.20% | 70.21% | 74.73% | 76.14% | 53.66% |
| Domain-MoE (PatchGate 软门控 + E4-Loose) | 93.50% | 66.68% | 88.96% | 74.76% | 75.89% | 76.02% | 52.43% |
| Domain-MoE (PatchGate 硬路由 + E3) | 93.35% | 65.81% | 87.82% | 84.34% | 74.44% | 75.44% | 53.34% |
| Domain-MoE (EmbGate 硬路由 + E4-Loose) | 93.50% | 66.63% | 89.20% | 70.21% | 74.56% | 76.15% | 53.72% |

## 2. Domain-Aware MoE 路由器审计（仅用 700 Kvasir + 300 COCO 训练集训练）

```json
{
  "PatchGate_single_pass": {
    "params": 152193,
    "kvasir_acc_pct": 100.0,
    "coco_acc_pct": 99.0,
    "overall_acc_pct": 99.6,
    "auroc": 0.9998,
    "kvasir_min_prob": 0.5020362734794617,
    "coco_max_prob": 0.6947285532951355
  },
  "EmbGate_semantic": {
    "params": 50817,
    "kvasir_acc_pct": 100.0,
    "coco_acc_pct": 99.0,
    "overall_acc_pct": 99.6,
    "auroc": 0.9939333333333333,
    "kvasir_min_prob": 0.7115854024887085,
    "coco_max_prob": 0.9683778285980225
  }
}
```

## 3. 跨医院零样本 OOD 泛化（仅 Kvasir-SEG 训练，未见医院数据直接评测）

| 方法 | CVC-ClinicDB 粗框 / +30%松框 Dice | CVC-ColonDB 粗框 / +30%松框 Dice | ETIS-LaribPolypDB 粗框 / +30%松框 Dice |
| :--- | ---: | ---: | ---: |
| E0 | 80.84% / 52.52% | 84.32% / 59.35% | 90.30% / 75.67% |
| E3 | 88.11% / 80.44% | 88.62% / 79.75% | 91.20% / 81.55% |
| E4_sealed | 89.28% / 79.81% | 89.28% / 81.82% | 90.06% / 82.43% |
| E4_loose | 89.04% / 82.36% | 89.17% / 82.65% | 90.09% / 83.87% |
| E4_distill | 88.81% / 80.57% | 89.00% / 80.42% | 90.48% / 82.30% |
| ConvLoRA | 90.06% / 76.84% | 90.45% / 82.22% | 91.59% / 80.94% |

### Domain Router 在未见医院数据上的域识别召回率

```json
{
  "CVC-ClinicDB": {
    "n": 123,
    "patch_gate_polyp_recall_pct": 90.2439024390244,
    "patch_gate_mean_prob": 0.6876908033722784,
    "emb_gate_polyp_recall_pct": 100.0,
    "emb_gate_mean_prob": 0.9147163542305551
  },
  "CVC-ColonDB": {
    "n": 76,
    "patch_gate_polyp_recall_pct": 55.26315789473685,
    "patch_gate_mean_prob": 0.5074770864785502,
    "emb_gate_polyp_recall_pct": 100.0,
    "emb_gate_mean_prob": 0.9814988398238232
  },
  "ETIS-LaribPolypDB": {
    "n": 196,
    "patch_gate_polyp_recall_pct": 96.42857142857143,
    "patch_gate_mean_prob": 0.7068220784469527,
    "emb_gate_polyp_recall_pct": 100.0,
    "emb_gate_mean_prob": 0.927251761056939
  }
}
```
