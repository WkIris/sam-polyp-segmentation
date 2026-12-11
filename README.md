# SAM 息肉分割 · 特定领域图像分割项目（作业二）

本项目基于 **SAM (ViT-B)** 进行肠镜息肉分割领域微调与通用能力保留研究，包含从基础微调（E0–E4）、松框鲁棒性训练，到最新五阶段算法优化（**WiSE-FT 帕累托分析、Domain-Aware MoE 域感知路由、无标注双层自蒸馏 `E4-Distill`、Conv-LoRA 架构升级、以及三家未见医院零样本 OOD 泛化评测**）的全部代码、数据集压缩包、微调权重、逐图结果、PPT 与 300 DPI 论文级图表。

---

## 快速上手（给队友）

### 1. 获取全部权重与数据集（GitHub Release `v1.0-experiment-assets`）
为保证 Git 仓库轻量、克隆极速，所有大体积权重与数据集均已完整上传至本仓库的 **GitHub Release (`v1.0-experiment-assets`)**（进入仓库右侧 `Releases` 即可一键下载，或执行 `gh release download v1.0-experiment-assets`）：

| Release 附件 | 大小 | 说明 |
| :--- | ---: | :--- |
| `sam_vit_b_01ec64.pth` | 358 MB | Meta 原版 SAM ViT-B 底座权重（SHA-256: `ec2df627...8c912`），也可从 [Meta 官方直链](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) 下载 |
| `finetuned_weights_all.zip` | ~100 MB | 全部核心微调权重包：`E1`、`E2`、`E3`、`E4_control`、`E4_loose`、`E4_distill`、`ConvLoRA` 及固定版 `SAM-6fdee8f.zip` |
| `KvasirSEG_data_splits_v1.zip` | 44 MB | Kvasir-SEG 完整 1,000 张数据及 700/150/150 固定划分 |
| `COCO_replay300_val100_v20261202.zip` | 62 MB | COCO 300 回放 + 100 验证实例包 |
| `B_handoff_E4_replay_v20261130.zip` | 15 MB | B 正式测试 `E4_replay_epoch3.pt`、测试提示表与正式成绩汇总 |
| `E4_replay_scripts_logs_v20261202.zip` | 0.25 MB | B 的 E4 回放训练与评测脚本 |

*(注：超轻量的域路由器权重 `emb_gate.pt` 200 KB 与 `patch_gate.pt` 600 KB 已直接随代码库提交在 `exports/opt_suite_20261211/stage2_domain_moe/` 中。)*

### 2. 仓库核心内容导航

| 目录 / 文件 | 内容说明 |
| :--- | :--- |
| `sam_polyp/` | 核心训练、推理、评测与单测代码（LoRA、边界 IoU、松框/扰动框等） |
| `ops/` | 历史云端同步、多轮消融汇总与画图脚本 |
| `opt_suite_20261211/` | **最新五阶段优化实验脚本**（WiSE-FT + 1-Point 体检、Domain-MoE、无标注自蒸馏、Conv-LoRA、跨医院 OOD 评测与 300 DPI 出图） |
| `exports/opt_suite_20261211/` | **最新五阶段全部实验结果**：`stage5_ood_and_figures/summary_tables.md`、4 张 300 DPI 论文图（`fig1`–`fig4`）、逐图 CSV、及最新权重（`emb_gate.pt`、`patch_gate.pt`、`stage3_distill/epoch_3.pt`、`stage4_conv_lora/best.pt`） |
| `exports/SAM_E4最后一轮_20261202/` | 同轮对照 `control/epoch_3.pt` 与松框版 `loose/epoch_3.pt` 权重及验证表 |
| `exports/eLearning_阶段交接_20261129/` | E1–E3 权重、固定划分 `splits/` 及固定版本 SAM 源码 `SAM-6fdee8f.zip` |
| `exports/*.md` & `exports/*.pptx` | 课堂 5 分钟展示 PPT（最新版 `SAM息肉分割_五分钟课堂展示_含COCO对比.pptx`）、讲稿、项目完整性说明与算法设计报告小节 |
| `交给A_KvasirSEG_数据与固定划分_v1.zip` | Kvasir-SEG 完整 1,000 张数据及 700/150/150 固定划分 |
| `COCO_回放300_验证100_实例包_20261202.zip` | COCO 300 回放 + 100 验证实例包 |
| `B_评测交接包_E4_replay与粗框_20261130.zip` | B 正式测试 `E4_replay_epoch3.pt`、测试提示表与正式成绩汇总 |
| `E4_replay_训练脚本与日志_20261202.zip` | B 的 E4 回放训练与评测脚本 |

### 3. 核心实验结论速览（冻结验证集：Kvasir 150 + COCO 100，FP32）

| 方法 | Kvasir 粗框 Dice | Kvasir 边界 IoU | Kvasir +30%松框 | COCO 粗框 IoU | COCO 小目标 IoU | COCO 1-Point IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 (原版 SAM) | 79.22% | 43.75% | 47.15% | 74.74% | 76.15% | **54.19%** |
| E3 (纯息肉 LoRA) | 93.35% | 65.81% | 87.82% | 59.93% | 49.07% | 27.21% |
| **Conv-LoRA (ICLR 2024)** | 93.29% | **66.96%** | 85.10% | 67.00% | 59.52% | 37.28% |
| E4-Replay (有标注回放) | **93.76%** | 66.83% | 87.74% | 72.57% | 69.50% | 44.25% |
| E4-Loose (回放+松框) | 93.50% | 66.63% | **89.20%** | 72.94% | 69.42% | 43.93% |
| **E4-Distill (无标注自蒸馏)** | 93.60% | 66.27% | 88.38% | **73.16%** | **70.53%** | **47.12%** |
| **Domain-MoE (EmbGate + E4-Loose)** | 93.50% | 66.63% | **89.20%** | **74.56%** | **76.15%** | **53.72%** |

> 跨医院零样本 OOD（CVC-ClinicDB 123 张、CVC-ColonDB 76 张、ETIS-LaribPolypDB 196 张）：
> - **`EmbGate`（50K 参数语义路由器）** 在 3 家未见医院全部 **395/395（100.0%）** 精准路由至息肉专家；
> - **`Conv-LoRA`** 在三家未见医院常规粗框 Dice 全部第一（`90.06% / 90.45% / 91.59%`，ETIS 边界 IoU `74.00%`）；
> - **`E4-Loose / EmbGate-MoE`** 在三家未见医院 +30% 松框压力测试全部第一（`82.36% / 82.65% / 83.87%`）。

---

## 原有基础环境安装与复现命令

准备 Python 3.12、与 GPU 兼容的 PyTorch / TorchVision、NumPy、Pillow、Matplotlib 和 Scikit-learn，并安装固定版本 SAM（revision `6fdee8f2727f4506cfbbe553e23b895e27956588`）：

```sh
python -m zipfile -e exports/E3_双框与局部放大_20261130/SAM-6fdee8f.zip vendor
python -m pip install ./vendor/segment-anything-6fdee8f2727f4506cfbbe553e23b895e27956588 numpy pillow matplotlib scikit-learn
```

### 基础验证与推理示例

```sh
# 验证集评分
python -m sam_polyp.evaluate score --base exports/sam_vit_b_01ec64.pth --weights exports/eLearning_阶段交接_20261129/outputs/E3/best.pt --data-root DATA_ROOT --manifest exports/eLearning_阶段交接_20261129/outputs/val_prompts.csv --output check_E3 --limit 2

# 人工画框单图演示
python -m sam_polyp.evaluate predict --base exports/sam_vit_b_01ec64.pth --weights exports/SAM_E4最后一轮_20261202/loose/epoch_3.pt --image sample.jpg --box x0 y0 x1 y1 --output mask.png

# 复现基础训练（E1/E2/E3）
python -m sam_polyp.train --base exports/sam_vit_b_01ec64.pth --data-root DATA_ROOT --val-prompts val_prompts.csv --experiment E3 --run rerun_E3 --cache feature_cache --epochs 5 --audit
```
