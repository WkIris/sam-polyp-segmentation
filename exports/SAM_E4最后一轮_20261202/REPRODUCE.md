# 本机复现最后一轮对照

从计算机视觉项目根目录运行。依赖为本机 `.conda` 中的 Python、可用的 CUDA/BF16，以及 A 归档的 SAM 固定版本。项目根目录需要原有息肉数据 ZIP、B 的 11 月 30 日评测 ZIP、B 的 12 月 2 日两个 ZIP 和 `exports` 下的官方基础权重与 A 的 E3 权重。

```powershell
$py = 'D:/Code_school/cv/.conda/python.exe'
$job = (Resolve-Path '.sam-work/e4_final_round_20261202').Path
$env:PYTHONPATH = (Resolve-Path '.sam-work/handoff-check-f7eb663b/vendor/segment-anything-6fdee8f2727f4506cfbbe553e23b895e27956588').Path
$base = (Resolve-Path 'exports/sam_vit_b_01ec64.pth').Path
$trainer = "$job/project/baseline/train_matched.py"
$runs = "$job/project/runs"
& $py "$job/prepare.py"
& $py "$job/adapt_trainer.py"
& $py $trainer --verify-only
& $py $trainer --base $base --smoke --loose --output "$runs/reproduce_smoke"
& $py $trainer --base $base --output "$runs/reproduce_e4"
& $py $trainer --base $base --loose --output "$runs/reproduce_loose"
$env:NVIDIA_TF32_OVERRIDE = '0'
& $py "$job/evaluate_matched.py" --base $base --control "$runs/reproduce_e4/epoch_3.pt" --loose "$runs/reproduce_loose/epoch_3.pt" --output "$job/reproduce_validation"
```

每条命令成功后再运行下一条。输出目录必须是新目录。一次完整训练轮次结束后可在原命令加 `--resume` 继续。

两组按同一序列训练，只有松框组更换部分息肉提示框。实际改变坐标的息肉图数量是第 1、2、3 轮各 166、175、162 张。第 2 轮还有两张被选中的图，框裁到图像边缘后坐标与原框相同。300 张 COCO 回放图的提示框不变。

历史 E4 使用原始交接权重，比较采用三份固定的第 3 轮权重。评测使用 150 张息肉验证图、100 个 COCO 验证实例、单框单掩码、FP32。息肉的 30% 外扩增益按 146 个相似图像组计算配对区间。正式测试图和标注不纳入此次运行。
