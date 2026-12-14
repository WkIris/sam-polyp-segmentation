# 换一批普通照片，框与点还管用吗？

此处仅进行外部评估。选图与评分规则在这批图片首次推理前确定，结果不用于训练、调参、选轮次或挑选模型。固定记录所有选中的图片，失败项必须披露，不能按得分替换。与本项目原有的 200 个 COCO 正式测试实例完全分开。

## 取样和来源

来源为 Parkhi 等在 CVPR 2012 发表的 [Cats and Dogs 与 Oxford-IIIT Pet 官方数据](https://www.robots.ox.ac.uk/~vgg/data/pets/)。从作者发布的 `annotations/test.txt` 按 37 类各选 3 张，共 111 张。各类内根据 `SHA256("box-point-v1:20261213:" + 文件名主干)` 的十六进制值升序取前三。采用 [TensorFlow Datasets 公布的两份 SHA-256 校验值](https://raw.githubusercontent.com/tensorflow/datasets/master/tensorflow_datasets/datasets/oxford_iiit_pet/checksums.tsv) 校验原包。只保存分数、文件名、哈希和提示坐标供核对，本地保留入选的 111 张原始照片、掩码和官方标注包。

三值掩码按原包 README 解释，1 为前景，2 为背景，3 为未分类。只在 1 和 2 上计算 IoU，第三类既不奖励也不惩罚。由前景的外接框按原协议模拟四边各最多 10% 的独立扰动。单点分别取距背景最远处和 3 个均匀抽取的前景像素，每次独立预测，三次随机点击按图平均。每次仅给一个正点。这里评估的是预先给出位置后的宠物区域分割，和官方品种分类或头部检测的评分范围不同。

## 比较计划

固定比较原版、正式 E4、新一轮纯框回放、框点混合、仅轮廓蒸馏、双层蒸馏以及原先的 EmbGate 路由系统。路由仍用原版 SAM 编码和 0.5 阈值，选择原版或原有 E4-Loose，不用任何本轮结果改变分支。后四个新训练模型全部使用末轮。自然图像优先比较同组中 COCO 单点提示是否受益，以及换到宠物图能否重复。同时在原有 COCO 100 张验证图上按同样方法加测随机点击，和最中心模拟点击比较，防止只挑容易的位置。各提示使用相同图片和位置。报告 37 个类别分组重抽样区间，COCO 按图抽样，两套数据各算各的。额外验证只作描述，主要假设和校正范围仍按[三组对照](../README.md)。

没有医生或用户实际点击。宠物只覆盖普通场景的一小部分。与训练使用的数据来源不同，仍不能保证和大模型预训练素材或其他互联网图片完全无重合。

## 事后增加的息肉随机点击分析

在核对混合组、纯框组的 150 张 Kvasir 验证图时，发现原先保存的内部正点成绩差别较大。两组的 2,100 个息肉训练步骤均只给框，点仅在 COCO 回放中使用。因此在观察到这一现象后，增加一次同图随机点击复核。记录在 2026 年 12 月 13 日 03 时许写入，仅掩码蒸馏尚在训练，随机点击结果尚未生成。这项分析属于事后探索，独立保存在 polyp_click 文件中，不修改三项主要比较。

与自然图像使用相同的选点算法、固定种子和逐图聚合方法。每幅图单独给三次随机正点，先平均三次 Dice，再按 146 个相似组进行配对重抽样。这里只检验单个正点的反应，不能外推到医生点击或多轮交互。重载核查对框和最深点各自计算逐图绝对偏差，平均值须低于 0.1 个百分点，另记最大误差和超出 1 个百分点的图号。

## 复跑方法

本地复核可直接运行 `python -B -m followup.pets.prepare --offline`。脚本从官方标注包重新选取样本，核对已保存的 111 张原图与掩码、固定清单和 COCO 排重记录。若没有 `images.tar.gz`，默认使用这条路径。重新抽取全集中的其他图片才需要抓取完整照片包。

在新机器上，从仓库根目录依次运行以下命令。下载已校验过的原包时程序会自动跳过。评测程序默认需要六组对照已结束，且原始模型、EmbGate、固定版本 SAM 和数据包都在本机。若已生成完整结果，重复评测请指定新的 `--out`，汇总时用 `--input` 指向其 `full` 子目录。

```powershell
..\.conda\python.exe -B -X utf8 followup/pets/fetch.py
..\.conda\python.exe -B -X utf8 followup/pets/prepare.py
..\.conda\python.exe -B -X utf8 followup/pets/evaluate.py
..\.conda\python.exe -B -X utf8 followup/pets/compare.py
..\.conda\python.exe -B -X utf8 followup/pets/polyp_clicks.py
..\.conda\python.exe -B -X utf8 followup/pets/compare_gates.py
```

独立重建数据后，可给 `prepare.py` 传 `--coco assets/COCO_replay300_val100_v20261202.zip`。给 `evaluate.py` 传 `--project`、`--base`、`--vendor`、`--runs` 参数与训练时保持一致，`--loose` 指向原权重总包中的 `E4_loose/epoch_3.pt`。汇总时也指定同一个 `--runs`。原版与微调版均以同样的 FP32 精度评估，同一张图只编码一次，逐个独立送入提示。路由结果由固定分支分数和该分支实际预测确定，不用真值选分支。

清单包含原始文件指纹、解码后 RGB 指纹、目标面积及与 COCO 最近邻的差异哈希距离。111 张图与训练、验证的 400 张 COCO 图像之间没有发现完全重复。近似检索不能排除变形、裁剪或拍摄对象相同的情况。

在得到 EmbGate 的宠物图分流结果后，作为事后对照，用 CPU 运行原有 PatchGate，使用同样的 0.5 门槛，不做训练和阈值调整。compare_gates.py 读取 evaluate.py 中 E0 的三张逐图表，另行汇总两种分类器选对分支的图数。非默认输出时用 --scores 指定预测的 full 子目录。分割损失分析保持预定的 EmbGate 方案。
