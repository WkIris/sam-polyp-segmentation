# SAM 息肉分割与通用能力保留

给出一个粗略的框，SAM 能把肠镜里的息肉描得更准，同时保住分割普通物体的能力吗？我们在 Kvasir-SEG 上微调 SAM ViT-B，再把带标注的普通物体混回训练。用**同一份 E4 权重**做正式测试，息肉 Dice 从 79.91% 提到 93.65%，普通物体 IoU 从 71.56% 变为 71.03%。

[实验报告](exports/课程最终版/实验报告.pdf) · [课堂展示](exports/课程最终版/课堂展示.pptx) · [讲稿与答辩](exports/课程最终版/五分钟讲稿.md) · [实验全记录](exports/课程最终版/实验全记录.md) · [复现材料](exports/课程最终版/复现材料/使用说明.md)

**12 月 14 日课程最终版**围绕同一个模型的正式成绩、框画得偏大时的表现和只给一个点时的表现。课堂展示 5 分钟，答辩 5 分钟。主讲 16 页，另 10 页隐藏供答辩查阅。第 16 页底部可按话题跳转。[可编辑正文](exports/课程最终版/复现材料/报告源码/实验报告.md)与[排版说明](exports/课程最终版/复现材料/报告源码/README.md)随完整包保留。

新增复验在同一台机器上比较四种提示训练，每种重复三次。给每边外扩 30% 的大框，松框训练三次平均提高 2.05 个百分点。相对纯框组，把普通图一半的框换成点，COCO 单点 IoU 平均提高 10.17 个百分点，粗框 IoU 下降 1.59 个百分点。每图分别练框和点后，粗框比框点各半组平均回升 0.67 个百分点。以上均为验证集结果。

## 在新机器上复现

[复现指南](followup/release/README.md) · [课程与逐轮权重 v2.0](https://github.com/WkIris/sam-polyp-segmentation/releases/tag/v2.0-course-final) · [原始输入 v1.0](https://github.com/WkIris/sam-polyp-segmentation/releases/tag/v1.0-experiment-assets)

**只核对报告数字**可直接克隆仓库，在根目录运行以下命令。只需要 Python 3.11 或更高版本，无需下载权重包或安装深度学习框架。

```sh
python -X utf8 -B exports/课程最终版/复现材料/check_course_tables.py
python -X utf8 -B exports/课程最终版/复现材料/报告源码/verify_tables.py
```

**核对逐轮训练和预测**可运行 `python -X utf8 -B followup/release/restore.py --base --course --extra`。脚本调用 GitHub CLI，核对两版附件的 SHA-256，再按原目录还原。已下载附件也可以离线使用。只想从头训练时用 `--base`，避免训练脚本跳过已完成的实验。详见[复现步骤与数据范围](followup/release/README.md)。

- [课程完整包](https://github.com/WkIris/sam-polyp-segmentation/releases/download/v2.0-course-final/SAM-course-final.zip)含正式 E4、报告及源文件、课堂展示、讲稿、实验记录和核查脚本。
- [课堂包](https://github.com/WkIris/sam-polyp-segmentation/releases/download/v2.0-course-final/SAM-classroom.zip)仅含报告、展示和讲稿。
- [复验方案](followup/course_plan.md)记录四组对照与三次重复训练。[前期六组实验](followup/README.md)和[补充统计](exports/期末提交/补充统计/)保留训练和分析依据。

## 正式测试

Kvasir-SEG 按相似图片分组，训练、验证和测试分别为 700、150 和 150 张。COCO 回放、验证和测试分别用 300、100 和 200 个物体。用标注生成外接框，每条边随机偏移最多对应边长的 10%，同一张图上的提示对所有方法保持一致。

| 方法 | 息肉 Dice，150 张 | 普通物体 IoU，200 个 |
| --- | ---: | ---: |
| E0 原版 SAM | 79.91% | 71.56% |
| E3 只微调息肉 | 92.33% | 61.02% |
| E3 继续只练息肉，第 2 轮 | 93.14% | 63.19% |
| **E4 有标注回放，第 3 轮** | **93.65%** | **71.03%** |

正式测试来源为[正式成绩表](exports/课程最终版/复现材料/正式与历史对照/official.csv)，原始记录见 v1.0 交接包的 `results/comparison.csv`。以下探索使用验证集和外部数据，分别比较各自的对照组。

## 早期探索记录

下文保留原始实验批次、单次训练的结果和备选方法。课堂展示与三次重复训练的结论以[实验全记录](exports/课程最终版/实验全记录.md)为准。

1. **框画大时怎样少圈背景？** 在相同步数、相同起点的对照中，松框训练使四边各外扩 30% 时的验证 Dice 从 87.43% 提到 89.20%。150 张里 111 张改善、39 张退步。常规粗框下均值降低 0.14 个百分点。卷积版 LoRA 另加 2,352 个参数。逐步配平初始化、图片、框和学习率后，边界 IoU 的原有优势未能重现。
2. **单点提示有没有恢复？** E4 的小目标和单点 IoU 分别比原版低 6.65、9.93 个百分点。保持训练量不变，每轮把一半 COCO 框换为前景点，单点 IoU 提高 10.77 个百分点，粗框 IoU 下降 2.28 个百分点。另将教师监督拆开，增加特征项只提高 0.21 个百分点，区间跨零。所有版本都需要标注生成提示。
3. **能否按图选模型？** 50,817 个参数的 EmbGate 把 395 张外部息肉图都送到了息肉分支，100 张 COCO 验证图中有 99 张用回原版。但在另选的 111 张宠物图里，22 张也被送到了息肉分支。COCO 唯一选错的香蕉图上，单点 IoU 从 85.29% 降至 38.86%。这个结果衡量两套参数组成的系统，单模型保留程度以 E4 为准。

### 验证集对照

下表使用 150 张 Kvasir-SEG 验证图和 100 个 COCO 验证实例。小目标是这 100 个实例中的 42 个。粗框和单点均由标注模拟。

| 方法 | Kvasir 粗框 Dice | Kvasir 边界 IoU | Kvasir +30% 松框 Dice | COCO 粗框 IoU | COCO 小目标 IoU | COCO 1-Point IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 (原版 SAM) | 79.22% | 43.75% | 47.15% | 74.74% | 76.15% | 54.19% |
| E3 (纯息肉 LoRA) | 93.35% | 65.81% | 87.82% | 59.93% | 49.07% | 27.21% |
| 首轮 Conv-LoRA 改写版 | 93.29% | 66.96% | 85.10% | 67.00% | 59.52% | 37.28% |
| E4-Replay (有标注回放) | 93.76% | 66.83% | 87.74% | 72.57% | 69.50% | 44.25% |
| E4-Loose (回放+松框) | 93.50% | 66.63% | 89.20% | 72.94% | 69.42% | 43.93% |
| 首轮 E4-Distill (教师蒸馏) | 93.60% | 66.27% | 88.38% | 73.16% | 70.53% | 47.12% |
| Domain-MoE (EmbGate + E4-Loose) | 93.50% | 66.63% | 89.20% | 74.56% | 76.15% | 53.72% |

在 CVC-ClinicDB（123 张）、CVC-ColonDB（76 张）和 ETIS-LaribPolypDB（196 张）上，早期卷积版的常规粗框 Dice 均值在所比较的模型中最高。四边各外扩 30% 后，松框版在六个单模型中的平均 Dice 最高。三套数据仅用于外部评估，无法据此确认医院或患者相互独立。详见[外部逐图记录](exports/opt_suite_20261211/stage5_ood_and_figures/ood_per_sample.csv)和[差值区间](exports/期末提交/补充统计/README.md)。

### 新增六组复验

统一使用末轮结果。下面四个回放组都从 E3 起步，息肉图混入相同比例的松框。最后两个卷积对照组从预训练 SAM 出发，不做回放。本表只用于组内对照。

| 方法 | Kvasir 粗框 Dice | Kvasir 边界 IoU | Kvasir +30% 松框 Dice | COCO 粗框 IoU | COCO 小目标 IoU | COCO 1-Point IoU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 人工监督，仅框 | 93.52% | 66.45% | 89.12% | 72.83% | 70.42% | 42.68% |
| 人工监督，框与点 | 93.37% | 66.08% | 89.27% | 70.55% | 67.80% | 53.45% |
| 教师掩码 | 93.47% | 66.38% | 89.36% | 72.67% | 70.66% | 44.96% |
| 教师掩码和特征 | 93.37% | 66.14% | 89.37% | 72.73% | 70.83% | 45.17% |
| 普通 LoRA | 93.10% | 66.46% | 85.18% | 67.14% | 59.14% | 37.79% |
| 卷积版 LoRA | 93.09% | 65.97% | 86.08% | 64.06% | 53.38% | 40.51% |

[事先确定的主比较与运行说明](followup/README.md) · [重建训练数据](followup/prepare/README.md) · [逐轮记录与随机点击](exports/期末提交/补充统计/新一轮对照/README.md)

六组实验的逐轮权重和训练记录见 v2.0 的 `replay-42.zip` 和 `supplement.zip`。报告中的框和点均由标注模拟。

## 基础数据与权重清单

本地的 `assets/` 保存数据和微调权重，原始底座保留在 `exports/sam_vit_b_01ec64.pth`。新机器可在 [GitHub Release v1.0-experiment-assets](https://github.com/WkIris/sam-polyp-segmentation/releases/tag/v1.0-experiment-assets) 选择需要的文件，或在仓库根目录用下列命令下载。

```sh
gh release download v1.0-experiment-assets -p "*.zip" -D assets
gh release download v1.0-experiment-assets -p sam_vit_b_01ec64.pth -D exports
```

| Release 附件 | 大小 | 说明 |
| :--- | ---: | :--- |
| `sam_vit_b_01ec64.pth` | 358 MB | Meta 原版 SAM ViT-B 底座权重，也可从 [Meta 官方直链](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) 下载 |
| `finetuned_weights_all.zip` | ~100 MB | 微调权重包，包含 `E1`、`E2`、`E3`、`E4_control`、`E4_loose`、`E4_distill`、`ConvLoRA` 及固定版 `SAM-6fdee8f.zip` |
| `KvasirSEG_data_splits_v1.zip` | 44 MB | Kvasir-SEG 完整 1,000 张数据及 700/150/150 固定划分 |
| `COCO_replay300_val100_v20261202.zip` | 62 MB | COCO 300 回放 + 100 验证实例包 |
| `B_handoff_E4_replay_v20261130.zip` | 15 MB | B 正式测试 `E4_replay_epoch3.pt`、测试提示表与正式成绩汇总 |
| `E4_replay_scripts_logs_v20261202.zip` | 0.25 MB | B 的 E4 回放训练与评测脚本 |

路由权重 `emb_gate.pt` 和 `patch_gate.pt` 已随[验证结果](exports/opt_suite_20261211/stage2_domain_moe/)一并保存。外部数据原图需另行准备，来源和使用子集见实验报告第 2 节。

## 从两个样本复核正式 E4

在[重建输入](followup/release/README.md)后，用 CPU 复跑两张验证样例。以下是 PowerShell 命令。

```powershell
$env:PYTHONPATH = (Resolve-Path '.sam-work/portable/vendor').Path
python exports/期末提交/补充统计/check_e4.py --base exports/sam_vit_b_01ec64.pth --kvasir assets/KvasirSEG_data_splits_v1.zip --coco assets/COCO_replay300_val100_v20261202.zip --handoff assets/B_handoff_E4_replay_v20261130.zip --out e4_check
```

本地复核得到息肉 Dice 97.2398%、电车 IoU 83.0985%，与归档一致。另见[单图错例复跑和配对统计](exports/期末提交/补充统计/README.md)。

## 代码与记录

| 目录 | 内容 |
| --- | --- |
| [sam_polyp](sam_polyp/) | 训练、推理、评测、LoRA 与提示生成 |
| [ops](ops/) | 早期实验汇总、画图与云端操作脚本 |
| [opt_suite_20261211](opt_suite_20261211/) | 参数插值、路由、教师蒸馏、卷积和外部评估。复跑时需按本机数据及权重路径配置 |
| [五阶段实验记录](exports/opt_suite_20261211/) | 逐图结果、汇总表和图表。以期末报告中的数据范围和比较对象为准 |
| [E4 同轮对照](exports/SAM_E4最后一轮_20261202/) | 常规与松框训练、验证表 |
| [基础实验](exports/eLearning_阶段交接_20261129/) | 固定划分、验证提示和 E1 至 E3 的记录 |

### 其他本地示例

下列命令沿用本地解压后的路径。运行前替换数据目录、权重、输入图和框坐标。第一条仅检查 E3 的两张验证图，第二条使用松框版，第三条演示 E3 训练。

```sh
# 验证集评分
python -m sam_polyp.evaluate score --base exports/sam_vit_b_01ec64.pth --weights exports/eLearning_阶段交接_20261129/outputs/E3/best.pt --data-root DATA_ROOT --manifest exports/eLearning_阶段交接_20261129/outputs/val_prompts.csv --output check_E3 --limit 2

# 人工画框单图演示
python -m sam_polyp.evaluate predict --base exports/sam_vit_b_01ec64.pth --weights exports/SAM_E4最后一轮_20261202/loose/epoch_3.pt --image sample.jpg --box x0 y0 x1 y1 --output mask.png

# 复现基础训练（E1/E2/E3）
python -m sam_polyp.train --base exports/sam_vit_b_01ec64.pth --data-root DATA_ROOT --val-prompts val_prompts.csv --experiment E3 --run rerun_E3 --cache feature_cache --epochs 5 --audit
```
