# 从 GitHub 复现实验

在新目录打开命令行，先取与课程报告对应的代码。下文命令均在仓库根目录运行。

```sh
git clone --branch v2.0-course-final --depth 1 https://github.com/WkIris/sam-polyp-segmentation.git
cd sam-polyp-segmentation
```

| 目标 | 需要的文件 | 操作 |
| --- | --- | --- |
| 阅读报告、核对表格 | 仓库本身 | 第 1 节 |
| 用原权重和原始预测重新汇总 | v2.0 的 3 个 replay 包和 probes | 第 2 节，用 `--course` |
| 核查全部逐轮权重和训练输入 | v1.0 的 6 个附件与 v2.0 的 5 个实验包 | 第 2、3 节 |
| 自己训练 12 次 | v1.0 的 6 个附件，测宠物时另下载原图 | 第 2 节只用 `--base`，然后第 4 节 |

## 1. 直接核对报告

使用 Python 3.11 或 3.12 即可。正式成绩、E4 增量权重、验证预测、历史表格和报告源文件已放在[课程最终版](../../exports/课程最终版/)中。

```sh
python -X utf8 -B exports/课程最终版/复现材料/check_course_tables.py
python -X utf8 -B exports/课程最终版/复现材料/报告源码/verify_tables.py
```

第一条检查正式成绩、12 次训练的末轮结果、4,693 条框点复测和 133 项配对差值。第二条检查报告的 15 张表和两幅统计图。[报告排版说明](../../exports/课程最终版/复现材料/报告源码/README.md)包含重新生成 PDF 的方法。

## 2. 选择要还原的实验

以下步骤使用独立的 Python 环境。原机使用 Python 3.11、PyTorch 2.9.1 和 TorchVision 0.24.1。训练及原精度推理使用支持 BF16 的 NVIDIA 显卡，原环境为 CUDA 12.8。若需训练，请先按设备安装对应的 PyTorch 与 TorchVision。CPU 核查不要求显卡。

```sh
python -m pip install -r followup/release/requirements.txt
```

在下面三种用法中选一种。已登录的 GitHub CLI 可以直接下载。也可手工下载并在命令末尾加 `--offline`。放置方式见第 5 节。脚本对照仓库中的清单验证文件，只写缺失项，发现已有文件内容不同会停止。

```sh
# 只还原 12 次回放训练和逐图预测
python -X utf8 -B followup/release/restore.py --course

# 还原以上结果、原始输入和前期六组对照
python -X utf8 -B followup/release/restore.py --base --course --extra

# 只准备从头训练或重新运行验证所需的基础附件
python -X utf8 -B followup/release/restore.py --base
```

选用了 `--base` 时，首次运行下面两条命令。第一条需要新的输出目录，生成 2,526 个项目文件和固定版本的 SAM 源码。以后只需运行第二条核对读取结果。

```sh
python -X utf8 -B followup/prepare/prepare.py --assets assets
python -X utf8 -B followup/prepare/check_loaders.py
```

## 3. 用存档重算并检查训练过程

使用 `--course` 后，先从原始预测重新生成表格。输出保存在 `.sam-work/verified`，与[报告用表](../../exports/课程最终版/复现材料/末轮复验/)分开。单独重算这一步只需要 NumPy 和 Python 标准库。

```sh
python -X utf8 -B followup/course_summary.py --out .sam-work/verified
```

使用 `--base --course --extra` 和第 2 节的准备命令后，可继续检查 36 轮回放训练、前期六组对照和历史模型。

```sh
python -X utf8 -B followup/course_audit.py --project .sam-work/portable/project --out .sam-work/verified/audit.json
python -X utf8 -B followup/audit/runs.py --runs .sam-work/followup_1212/full --tensors
python -X utf8 -B followup/audit/check.py --project .sam-work/portable/project --vendor .sam-work/portable/vendor --weights --protocols --out .sam-work/verified/baseline.json
```

如果使用原始存档和相同的计算环境，可用下面的命令把重算出的 9 份文件逐一与提交版对照。该步骤只忽略换行差异。重新训练得到的结果或不同软件版本的浮点输出可能不完全相同。

```sh
python -X utf8 -B followup/release/verify.py --results .sam-work/verified
```

12 次回放训练共 36,000 次参数更新和 37,800 行验证记录。前期六组共 22 轮，其中种子 42 的 boxes 和 mixed 也用于课程版。两批合计有 52 份不重复的逐轮权重，另有两份按验证分选择的权重。保留这两组的原目录是为了核对实际使用的训练脚本。

## 4. 重新训练或重新做预测

为避免命中旧结果，请用新的仓库副本，按第 2 节只准备 `--base`，再运行以下两条命令。训练队列遇到已完成记录会直接核对并跳过。仅在原进程退出后重新启动同一命令以续跑。

```sh
python -X utf8 -B -u followup/course_queue.py --project .sam-work/portable/project --vendor .sam-work/portable/vendor
python -X utf8 -B followup/course_audit.py --project .sam-work/portable/project --out .sam-work/verified/audit.json
```

若想用存档权重重新做预测，可在全新副本中执行 `python -X utf8 -B followup/release/restore.py --base --course --no-probes` 并准备数据，跳过上面的训练步骤。`--no-probes` 不会清空已有预测。同样的模型在不同设备和软件版本上可能产生浮点差异，脚本会报告复载偏差。

下面两条命令从牛津公开来源下载原始 Pet 数据并依据清单取 111 张。接着核对 Kvasir 的 150 张、COCO 的 100 个实例和 Pet 的 111 张图，再用 E3 和 12 份末轮权重做框、单点和随机点复测。

```sh
python -X utf8 -B followup/pets/fetch.py
python -X utf8 -B followup/pets/prepare.py
python -X utf8 -B followup/course_probe.py --project .sam-work/portable/project --vendor .sam-work/portable/vendor --check-inputs
python -X utf8 -B -u followup/course_probe.py --project .sam-work/portable/project --vendor .sam-work/portable/vendor
python -X utf8 -B followup/course_summary.py --out .sam-work/verified
```

前期六组的训练方式另见[输入与训练命令](../prepare/README.md)。正式测试保留交接包的汇总。上述训练和复测只用训练集及验证集。三套外部肠镜数据保留 [395 张图的结果](../../exports/opt_suite_20261211/stage5_ood_and_figures/ood_per_sample.csv)，重新做外部推理仍需按报告来源取得原图与标注。仓库不包含完整 COCO 正式测试图像包。

## 5. 版本与附件

[v1.0 基础附件](https://github.com/WkIris/sam-polyp-segmentation/releases/tag/v1.0-experiment-assets)的五份 ZIP 放到 `assets/`，`sam_vit_b_01ec64.pth` 放到 `exports/`。参见[原始校验表](../prepare/SHA256SUMS.txt)。

[v2.0 课程版](https://github.com/WkIris/sam-polyp-segmentation/releases/tag/v2.0-course-final)的实验 ZIP 放到 `assets/`，无需手动展开。参见[本版校验表](SHA256SUMS.txt)。

| 文件 | 内容 |
| --- | --- |
| `replay-42.zip`、`replay-2026.zip`、`replay-3407.zip` | 每个种子四种训练方案的三轮增量权重、配置、训练轨迹和逐图验证 |
| `probes.zip` | 13 份配置和 39 份逐图复测表 |
| `supplement.zip` | 搭配 `replay-42.zip` 可还原前期六组。另含 21 份自然图评测表和两份前景补偿权重 |
| `early-experiments.zip` | 可选的旧版探索记录，含四份历史权重、程序和结果表。独立解压查阅即可 |
| `SAM-course-final.zip` | 完整课程包，与仓库内的课程最终版一致 |
| `SAM-classroom.zip` | 课堂展示、实验报告、五分钟讲稿 |

训练权重为增量，需配合 v1.0 中的 SAM 底座。仅核对已发布的报告表格无需这些大附件。
