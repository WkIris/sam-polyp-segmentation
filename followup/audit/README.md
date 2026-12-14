# 独立核查

在仓库根目录运行。下列命令不联网、不改训练结果，也不读取正式测试图或标注。数据与权重核查的结论在[简短报告](../../exports/期末提交/补充统计/独立审计/README.md)。

## 检查六组训练结果

只用 Python 标准库就能检查已经写完的轮次。请将 `--runs` 指向同时含有各实验子目录的路径。

```sh
python -B followup/audit/runs.py --runs .sam-work/followup_1212/full --partial
python -B followup/audit/runs.py --runs .sam-work/followup_1212/full --arms mixed boxes
python -B followup/audit/runs.py --runs .sam-work/followup_1212/full --tensors
```

- 第一条显示各组进度，尚未结束的组不会标为通过。第二条严格检查指定组。第三条要求六组全部结束，还会用 PyTorch 在 CPU 上检查参数数量、数值、轮次、是否有重复权重及最佳轮权重内容。
- 核查会读取每轮的训练轨迹、验证逐图表、配置、历史、增量权重和完成记录。回放固定 3 × 1,000 步，线性及卷积各 5 × 700 步。每次保存的图号、实例、提示类型和坐标按顺序计算指纹，同[独立预期](trace_reference.json)核对。坐标保留八位小数。每轮验证应有 1,050 行，逐一核对样本键、Dice 与 IoU 的对应关系和所有分组均值。
- `all_six_verified` 仅在六组全部通过时为真。退出码 1 表示核查失败，2 表示严格模式下尚未完成。加 `--partial` 只允许缺少完成状态，不忽略已写完轮次的错误。没有配置或只完成部分轮次时，需结合训练日志确认任务是否仍在运行。训练期间的临时文件不算结果。

## 检查数据、权重及初始化

第一条只读仓库内表格，检查划分、旧版与新版框坐标差异及极端值敏感性。另两条需原始 E4 训练与验证目录、归档权重及 SAM 源码，路径可替换。完整检查在本机 Python 3.11、PyTorch、TorchVision、NumPy、Pillow、SciPy 和 scikit-learn 环境通过。使用 `--out` 可将 JSON 保存到指定文件，省略时只打印。

```sh
python -B followup/audit/check.py
python -B followup/audit/check.py --project .sam-work/e4_final_round_20261202/project --vendor .work/upstream-sam-6fdee8f --protocols --weights
python -B followup/audit/trace_reference.py --project .sam-work/e4_final_round_20261202/project
```

第二条使用训练脚本自带的输入清单，仅核对指定的训练与验证数据。正式测试只核对图号清单与已有文件指纹。用[准备脚本](../prepare/prepare.py)重建目录后，可换成 `--project .sam-work/portable/project --vendor .sam-work/portable/vendor --base sam_vit_b_01ec64.pth`。本地没有全套旧权重时去掉 `--weights`，仍可复跑数据与初始化检查。第三条按原 B 框规则、固定松框方式和种子 42 独立生成训练轨迹指纹，无需使用训练结果。核查时保留原有预期文件，不用实际训练轨迹改写预期。

## 核查单点预测

使用 COCO 验证图 429109，比对 E3 从图像编码到单点解码的两条路径。脚本默认读取 `exports` 下的官方底座及 E3 权重，可传 `--base` 与 `--e3` 改变路径。已经安装固定版本 SAM 时可以省略 `--vendor`。

```sh
python -B followup/audit/check_point.py --coco COCO_replay300_val100_v20261202.zip --vendor .work/upstream-sam-6fdee8f
```

返回原始输出最大误差、二值预测不同的像素数和归档 IoU。此检查不运行反向传播，不代表整组训练已经通过。
