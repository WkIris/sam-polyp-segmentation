# 同设置的线性 LoRA 与卷积版对照

比较的是在秩为 4 的 Q、V 低秩分支中增加局部卷积和门控的整体效果。线性臂先构建与卷积臂相同的网络，再把 q_conv、v_conv 全部换成恒等映射。因此两臂的解码器、上下投影及全部冻结层从相同参数出发。新增 2,352 个可训练参数。两臂都使用完整 SAM ViT-B、1024 长边、单图训练、BF16、激活重算、AdamW、权重衰减 0.01、学习率 0.0001 余弦下降到 0.00001，调度固定为 3,500 步。

## 准备

在仓库根目录运行。Python 3.11 或更新版本，使用与本机显卡匹配的 PyTorch、TorchVision、NumPy、Pillow 和 SciPy。依赖仓库的 sam_polyp、ops/e4_loose_prompts.py、opt_suite_20261211/common.py 和 run_stage4_conv_lora.py。迁移时可指定三个参数。

- `--vendor` 为含 segment_anything 的固定源码根目录，版本 6fdee8f，默认 .work/upstream-sam-6fdee8f。
- `--base` 为原版 SAM ViT-B，默认 exports/sam_vit_b_01ec64.pth。
- `--project` 为准备好的本地数据目录，默认 .sam-work/e4_final_round_20261202/project。仅需 splits/train.txt、splits/val.txt、prompts/val_boxes_v1.json、data/Kvasir-SEG 中 700 张训练图和 150 张验证图及对应 masks、data/COCO-mini-v1/val.json 中列出的 100 组验证图片与标注。准备数据时保留原有文件名、字节和子目录。

训练入口只按已锁定的训练或验证名单读图，不扫描其他数据，不调用会访问留出集编号的历史加载器。程序检查 SAM 源码、权重、四份清单和 1,900 个图像或标注文件的指纹。

## 运行与恢复

```powershell
$py = '..\.conda\python.exe'
& $py -B followup/conv/train.py --arm linear --out .sam-work/conv_ablation/linear
& $py -B followup/conv/train.py --arm conv   --out .sam-work/conv_ablation/conv
& $py -B followup/conv/compare.py .sam-work/conv_ablation/linear .sam-work/conv_ablation/conv
```

若被中断，在原训练命令末尾加 `--resume`。每 100 步及验证前后自动保存 last.pt，可用 `--save-every` 更改间隔。恢复检查随机种子、模型初始化、训练预算、设备与软件配置，加载优化器、学习率、随机状态及本轮进度。恢复所在轮的耗时与显存读数仅用于估计，不用于性能结论。

两臂默认都用种子 42，换种子时对两条命令传同一个 `--seed` 并用新的输出目录。训练图次序和连续坐标粗框按 Stage 4 的逐轮规则生成，每轮保存图号、框及学习率轨迹。每轮评估 Kvasir 的 150 张图和 COCO 的 100 个实例，共 1,050 行。边界、单点与松框成绩只用于分析。最优轮次只按 Kvasir 粗框 Dice 确定，同分保留较早轮次。

## 输出与解释

优先对比第 5 轮的固定训练量结果，另报两臂各自最优轮次。每组的 epoch_5.pt 和 best.pt 只存增量参数，线性臂可用现有 E3 加载入口，卷积臂需使用对应结构。best_val_per_sample.csv 与历史 Stage 4 同列。compare.py 核对数据、配置、每轮轨迹、选模与样本对应关系，报告卷积臂减线性臂的差值。一次训练的差值不足以证明跨种子的稳定效果。

在已准备好的本地目录中，`python -B followup/conv/verify_cpu.py` 可独立比对历史 Stage 4 建模、随机数状态、3,500 个训练框及 150 对验证框。额外需要项目下原有的 baseline/evaluate_sam.py。历史卷积臂的种子 42 最优轮次为第 5 轮，可与新线性臂做初步核对。由于历史运行未记录完整设备、初值与轨迹，严格对照应在同一环境重新运行两臂。

## 小规模预实验

```powershell
& $py -B followup/conv/train.py --arm linear --out .sam-work/conv_ablation/linear --max-steps 4 --val-limit 1
& $py -B followup/conv/train.py --arm conv --out .sam-work/conv_ablation/conv --max-steps 4 --val-limit 1
```

`--max-steps` 与 `--epochs` 二选一。少于 3,500 步、限制每域验证数量或使用 `--device cpu` 时，结果放在独立的 pilot 子目录，余弦调度仍为 3,500 步。上面两次试跑的子目录名为 pilot_cuda_4_val1。compare.py 默认拒绝预实验，仅在显式加入 `--allow-pilot` 后用于检查流程。CPU 用 FP32，只验证流程。
