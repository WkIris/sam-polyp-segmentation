# SAM 息肉分割

计算机视觉大作业 · 11 月 29 日阶段材料

项目在同一批图和框提示下比较原版 SAM 与微调模型。Kvasir-SEG 用 Dice 和 IoU 衡量息肉预测与标注的重合程度，COCO 用逐实例平均 IoU 检查微调后在自然图上的表现。

## 从哪里开始

| 文件 | 内容 |
| --- | --- |
| [阶段进度](阶段进度.md) | 已完成的训练、验证结果及证据 |
| [11 月 29 日同步与后续](11月29日同步与后续.md) | 见面开场、交接事项和时间安排 |
| `sam_polyp/`、`vendor/` | 训练与评测代码、固定版的 SAM |
| `outputs/`、`splits/` | E1–E3 最佳权重、训练配置与日志、首次验证产物、固定数据划分和提示表 |
| `results/` | B 的原版验证、统一复跑验证、逐样本表和示例图 |
| `SHA256SUMS.txt` | 包内文件校验值 |

## 解压后复现

准备 Python 3.12、与显卡和 CUDA 匹配的 PyTorch 和 TorchVision。安装包内固定版本的 SAM，并安装 NumPy 和 Pillow。

```bash
python -m zipfile -e vendor/SAM-6fdee8f.zip vendor
python -m pip install ./vendor/segment-anything-6fdee8f2727f4506cfbbe553e23b895e27956588 numpy pillow
```

使用原版 `sam_vit_b_01ec64.pth`。把文件放到解压目录，核对其 SHA-256 为 `ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912`。复现训练用的完整续训文件随 A 的完整交接包交付。[原版权重来源](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)

解压队友原来的 Kvasir-SEG 数据包，把 `DATA_ROOT` 指向内层 `sam_polyp`，该目录应同时包含 `data/Kvasir-SEG/` 和 `splits/`。将下面第一行改成自己的数据路径。从包根目录运行，可复现第一张验证图的贴合框和粗框结果。

```bash
DATA_ROOT="/path/to/kvasir/sam_polyp"
export NVIDIA_TF32_OVERRIDE=0
python -m sam_polyp.evaluate score --base sam_vit_b_01ec64.pth --weights outputs/E3/best.pt --data-root "$DATA_ROOT" --manifest outputs/val_prompts.csv --output reproduction/E3 --precision fp32 --limit 2 --preview 2
```

PowerShell 中第一、二行可写成 `$DATA_ROOT = 'D:/数据目录/sam_polyp'` 和 `$env:NVIDIA_TF32_OVERRIDE = '0'`，评测命令相同。CPU 复现时追加 `--device cpu`。

复跑统一验证时移除 `--limit 2`。E0 省略 `--weights`，E1–E3 使用各自的 `outputs/E编号/best.pt`，每组设独立输出目录。COCO 评测由 B 提供固定提示表后走同一个 `score` 命令。CSV 填原图坐标、图像与目标 ID，以及相对数据目录的图片和掩码路径，具体规则见同步文档。

## 课程提交前

两人确认课堂是否允许人工框提示，以及 eLearning 的格式和大小限制。冻结模型、提示和阈值后，补齐两套正式测试结果、报告、PPT 和演示材料。项目分工及里程碑以小组的《SAM 息肉分割项目协作流程》Word 文档为准。
