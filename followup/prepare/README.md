# 从 Release 重建六组对照的输入

在仓库根目录操作。仅准备训练和验证所需的资料，不用旧机器上的 `.sam-work`、`.work` 或 `exports` 目录。底座只读，E3 和历史 E4 都逐字节复制，不修改权重。新目录与正在运行的实验相互独立。

## 准备与核验

本机使用 `assets/` 中的五份 ZIP 和 `exports/sam_vit_b_01ec64.pth`，无需再下载。下方命令按本机路径编写。

新环境使用 Python 3.11 或更高版本。把 [Release v1.0-experiment-assets](https://github.com/WkIris/sam-polyp-segmentation/releases/tag/v1.0-experiment-assets) 中的五份 ZIP 放入 `assets/`，底座放入 `exports/`。若六份都在 `assets/`，准备程序也能识别，训练时将 `--base` 改为相应路径。无需解压。

| 附件 | 实际用途 |
| --- | --- |
| `sam_vit_b_01ec64.pth` | 官方 SAM ViT-B 底座，原位校验 |
| `finetuned_weights_all.zip` | E3 初始权重和固定源码包 `SAM-6fdee8f.zip`，按文件内容校验，包内目录可变 |
| `KvasirSEG_data_splits_v1.zip` | 取 700 张训练图、150 张验证图及其掩码 |
| `COCO_replay300_val100_v20261202.zip` | 取 300 个回放实例、100 个验证实例的清单、原图及掩码 |
| `B_handoff_E4_replay_v20261130.zip` | 固定文件名划分、验证框和供核验的 E4 权重 |
| `E4_replay_scripts_logs_v20261202.zip` | 历史输入校验清单、训练和评测源码 |

第一条命令只用 Python 标准库。第二条需安装相互匹配的 PyTorch、TorchVision，以及 NumPy、Pillow 和 SciPy。它在 CPU 上直接调用两套训练代码的读取函数，核验顺序、图片、掩码和提示，导入固定的 SAM 源码，不构建模型或训练。

```sh
python -B followup/prepare/prepare.py --assets assets
python -B followup/prepare/check_loaders.py
```

默认生成 `.sam-work/portable/project` 和 `.sam-work/portable/vendor`。二者必须都是新目录。重复核验只需运行第二条命令。若换位置，第一条加 `--out 路径/project`，第二条加 `--project 路径/project`。准备脚本最后会打印供训练使用的三个路径参数。

通过核验后，可在支持 BF16 的 CUDA 环境中启动[六组训练](../README.md)。下面给出与上述默认路径对应的命令，结果另存至 `.sam-work/portable/runs`。

```sh
python -B -u followup/run_series.py --project .sam-work/portable/project --vendor .sam-work/portable/vendor --base exports/sam_vit_b_01ec64.pth --out .sam-work/portable/runs
```

## 输入边界

- 先校验历史清单、固定划分和验证提示，再从清单推导出 2,500 个允许读取的图像及掩码文件。只打开所列成员，不整包解压。按文件名或图号排查训练、验证与留出集重叠，无法据此判断患者身份。
- 历史清单共 2,521 项。沿用此前开发设置，明确排除 COCO 的 `test.json` 和 `integrity.json`，实核 2,519 项。另核对 7 个文件，包括清单自身、历史原始及适配训练脚本、两个辅助模块、图号凭证和历史 E4 权重。总共 2,526 个项目文件，另附 SAM 源码。对固定哈希不匹配的输入立即报错。
- 留出集信息限于 Kvasir 的 150 个文件名和 COCO 的 200 个图号。仓库中的 `sources/coco_formal_test_ids.json` 保存历史图号及来源文件的 SHA-256。构建和核验都不读取留出图像、掩码、提示或成绩表。原清单里的 `test_*.py` 为历史单元测试源码。
- `sources/adapt.py` 对归档的 `train_retention.py` 执行固定文本替换，还原本轮需要的 `train_matched.py`。`sources/matched_inputs.py` 和仓库中的 `ops/e4_loose_prompts.py` 同步写入新目录。输入和生成代码均以原始校验值为准。

## 旧归档与验证范围

原中文文件名的四份数据和脚本 ZIP 也可使用。若缺少权重总包，可通过 `--e3` 和 `--sam-zip` 指向已导出的两个原文件，或将原始交接目录 `exports/eLearning_阶段交接_20261129` 保留在附件目录下。底座可用 `--base` 单独指定。以旧目录为例，运行 `python -B followup/prepare/prepare.py --assets .`。

本地中文归档重建的 2,526 个文件与当前训练输入逐字节一致。另从 GitHub 下载正式的 `finetuned_weights_all.zip`，与其余 5 份本地原附件组成英文文件名目录。六份文件的 SHA-256 均逐一匹配 Release 公布的指纹。再次从空目录重建，2,519 个原始输入和 7 个补充文件校验通过，两套训练程序读取的 700 张训练图顺序、250 条验证记录和提示一致。精简附件检查还确认重建无须测试图片、标注、提示或分数。核对结果见[发布附件清单](SHA256SUMS.txt)。

