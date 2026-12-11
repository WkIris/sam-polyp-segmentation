# SAM 息肉分割｜B 的评测与交付清单

A 已完成 E1–E3 的训练，并把权重、评测代码和验证结果打包。B 先用一个样例确认能跑，再用自己的电脑完成两项正式评测，分别是 **150 张息肉测试图**和**约 200 张 COCO 自然图像**。E4 蒸馏是进阶实验。

## 1. 收包后先跑通一个样例

收到 `SAM息肉分割_A交接包.zip` 和 `sam_vit_b_01ec64.pth` 后，解压 ZIP，把原版权重放到解压目录，与 `README.md` 同级。再准备 B 原来的 Kvasir-SEG 数据目录，里面应同时有 `data/Kvasir-SEG/` 和 `splits/`。按交接包的 README 安装 PyTorch、TorchVision 和包内固定版本的 SAM。

在解压目录打开 PowerShell，把下面的数据路径换成自己的。默认用支持 BF16 的 CUDA 显卡。显卡不支持 BF16 时，将 `$runArgs` 改为 `@('--precision', 'fp32')`。用 CPU 时改为 `@('--device', 'cpu', '--precision', 'fp32')`。正式对比时各模型统一用同一套设置。

```powershell
$dataRoot = 'D:\你的数据目录\sam_polyp'
$base = 'sam_vit_b_01ec64.pth'
$runArgs = @()
Get-FileHash $base -Algorithm SHA256
python -m sam_polyp.evaluate score --base $base --weights outputs/E3/best.pt --data-root $dataRoot --manifest outputs/val_prompts.csv --output B_results/check_E3 --limit 2 --preview 2 @runArgs
```

权重哈希应和 `outputs/original.sha256` 的第一列一致。命令输出同一张验证图的两个结果，一个用贴合框，一个用粗框。用 `outputs/E3/reload_check/metrics.csv` 核对图像编号与分数。不同显卡或精度的分数可能略有差异，图像编号、框坐标和输出尺寸应一致。

## 2. 先固定两套正式评测数据

### 息肉测试 | Kvasir-SEG

- 沿用原先固定的 700／150／150 划分，正式息肉评测用 `splits/test.txt` 的 150 张。以下命令为每张图生成一个贴合框和一个四边最多偏移 10% 的粗框，保存唯一一份提示文件。四组模型共用这 300 条记录。
- 框来自标注，用来模拟人给出的定位提示。粗框 Dice 用作主要对比，表里同时列出两种框的平均 Dice 和 IoU。模型和设置由训练集、验证集决定，测试分数用于最终汇报。

```powershell
python -m sam_polyp.evaluate prompts --data-root $dataRoot --split test --output B_results/kvasir_test_prompts.csv
Get-FileHash "$dataRoot\splits\test.txt", 'B_results/kvasir_test_prompts.csv' -Algorithm SHA256
```

### 自然图像 | COCO

1. 用 COCO 2017 的实例分割标注。在 `val2017` 里固定约 100 张作验证、另约 200 张作最终测试，两组图像 ID 完全隔离。每张选一个有效的非 crowd 实例，固定选样种子（建议 42），保留图像 ID、实例 ID 和筛选规则。验证集供 E4 选设置，测试集供最终评测。[COCO 下载页](https://cocodataset.org/#download)
2. 用官方 API 的 `annToMask` 将实例标注转成原图尺寸的 PNG，背景为 0、目标为 255。从实例掩码取紧贴目标的外接框，按原图像素坐标填写左右、上下的最外侧前景像素。路径相对 COCO 数据目录，`instance_id` 填标注 ID，`condition` 可统一填 `exact`。分别保存验证和测试 CSV，并记录哈希。[COCO 官方 API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py)

```csv
image_id,instance_id,condition,image_path,mask_path,x0,y0,x1,y1
```

## 3. 跑正式对比并出表

用下面的 PowerShell 命令分别评测 E0–E3。E0 自动加载原版 SAM，E1–E3 加载各自交接的最佳权重。E3 的 LoRA 会随权重加载，所以 COCO 跑的是和息肉评测同一套模型。把 `$cocoRoot` 换成实际目录，COCO 测试表存为示例中的路径，或在调用时改路径。

```powershell
function Score-Set($data, $manifest, $resultDir) {
    foreach ($model in 'E0', 'E1', 'E2', 'E3') {
        $weights = @()
        if ($model -ne 'E0') { $weights = @('--weights', "outputs/$model/best.pt") }
        python -m sam_polyp.evaluate score --base $base --data-root $data --manifest $manifest --output "$resultDir/$model" --preview 8 @weights @runArgs
        if ($LASTEXITCODE -ne 0) { throw "$model 评测失败，请检查上面的输出。" }
    }
}

Score-Set $dataRoot 'B_results/kvasir_test_prompts.csv' 'B_results/kvasir'
$cocoRoot = 'D:\你的数据目录\COCO'
Score-Set $cocoRoot 'B_results/coco_test_prompts.csv' 'B_results/coco'
```

每组保留 `metrics.csv`（逐样本）和 `summary.json`（平均分）。检查息肉测试每组贴合框、粗框各 150 条，COCO 每组使用同一批约 200 个实例。通用能力用 **COCO 平均 IoU**，并报相对 E0 的变化百分点，例如 0.73 − 0.76 = −3 个百分点。

## 4. E4 蒸馏 | 有时间和算力再做

如果这一轮会纳入 E4，先用验证集完成选模，再打开正式测试结果。用原版 SAM 当固定教师，用 E3 的结构做学生，从同一份原版 ViT-B 权重和种子 42 重新起跑。息肉样本继续学习人工标注，COCO 训练图学习教师在同一张图、同一个框下给出的像素概率。COCO 训练只用 `train2017` 另选约 300–500 张。

- 和 E3 保持相同的领域训练次数，即 700 张 × 5 轮。按领域与自然图约 1:1 加入蒸馏样本，额外耗时单独记录。
- 蒸馏权重可先试 0.1、0.5、1.0。优先挑领域验证粗框 Dice 比 E3 最多低 1 个百分点、且 COCO 验证 IoU 最高的方案。没有符合条件的模型时，保留 E3 并如实记录。
- 交接包可复用数据、模型和评测代码。E4 蒸馏训练需要单独实现。若复用现有权重加载方式，权重文件内的结构标识仍填 `E3`，实验名 `E4` 记在配置和结果表里，并将该权重加入正式评测。如果时间有限，优先把 E0–E3 的两套正式评测做齐。

## 5. B 最后交回什么

- [ ] 一张正式结果总表，列出 E0–E3（及实际完成的 E4）的息肉贴合框／粗框 Dice、IoU，COCO IoU 和相对 E0 的变化。附带各模型的逐样本结果、平均分、数据与提示清单和校验值。
- [ ] 展示用对照图，能看到原图、标注、原版 SAM、微调 SAM。准备息肉与自然图的例子、至少两个失败案例，以及一张人工画框演示图。和 A 一起确认老师是否接受框提示。
- [ ] 报告的结果和局限部分，解释各步骤实际改善了什么。说明测试框来自标注、COCO 只是通用能力的小规模检验、息肉没有可核实的患者或序列编号。A 提供方法、训练设置、设备和引用信息，两人一起核对报告与 PPT。

按小组原计划，**12 月 15 日前锁定结果，12 月 19 日前备齐提交材料**。
