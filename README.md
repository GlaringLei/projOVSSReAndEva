# OVSS 实验工作空间

本项目目前负责：**固定评估样本，把模型预测与真值逐像素比较，保存统一的评价结果。**

除 `0 datasets/` 外，主要记住三个位置：**`1 preprocess/` 定名单，`calculate/` 算分，`calculate/runs/` 看结果。**

## 数据集复现

[下载清单](#下载与备份清单) · [目录树](#数据目录与元文件) · [生成 GT](#从原包生成-gt) · [迁移自检](#基准配置与迁移自检) · [模型评估](#ovss指标统计框架使用说明)

**9 个基准共用 6 套数据。** Git 忽略了 `0 datasets/`，迁移时请复制实际数据或在新机器上重建软链接，同时保留项目的 `calculate/configs/` 和 `1 preprocess/`。目录名区分大小写，图像 ID 和帧号保留前导零。

- **已有处理好的数据**可直接复用固定索引。离线算分需要配置、索引、GT 和预测，模型推理和重建索引还需要原图。
- **从零恢复**时，先按下表备齐原包和配套文件，再按目录树解压或生成 GT。尤其注意项目自制的映射表和脚本，官方数据包不含这些文件。

### 下载与备份清单

| 数据集 | 原始下载 | 另行保留 |
| --- | --- | --- |
| PASCAL VOC 2012 | [VOC2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/) 的 `VOCtrainval_11-May-2012.tar` | 包内已含语义 GT 和分割划分 |
| Pascal Context | [VOC2010](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2010/) 的 `VOCtrainval_03-May-2010.tar` 和 [Context](https://cs.stanford.edu/~roozbeh/pascal-context/) 的 `trainval.tar.gz` | 从项目网盘备份取回 `pc59_mapping.json`、`preprocess_pc59.py`、`README_PC59.md` |
| ScanNet-25k | [按官方流程申请下载](https://github.com/ScanNet/ScanNet#scannet-data)后获取 `scannet_frames_25k.zip` 和 `scannetv2-labels.combined.tsv` | [官方场景划分](https://github.com/ScanNet/ScanNet/tree/master/Tasks/Benchmark)中的 `scannetv2_train.txt`、`scannetv2_val.txt`、`scannetv2_test.txt` |
| COCO2017 | [COCO-Stuff 下载页](https://github.com/nightrome/cocostuff#downloads)的 `val2017.zip` 和 `stuffthingmaps_trainval2017.zip` | DINOde 版本 `0a2c518` 的 [Stuff 脚本](https://github.com/yoon307/DINOde/blob/0a2c5182c44107fdd8c786b2192fcc3c5e5bebd1/processing/coco_stuff/coco_stuff_processor.py)、[Object 脚本](https://github.com/yoon307/DINOde/blob/0a2c5182c44107fdd8c786b2192fcc3c5e5bebd1/processing/coco_object/coco_object_processor.py)和项目自存的两份映射表 |
| ADE20K | [ADE20K 官网](https://ade20k.csail.mit.edu/)的 Scene Parsing Benchmark，下载 `ADEChallengeData2016.zip` | 包内自带 `objectInfo150.txt` 和 `sceneCategories.txt`，重建索引时保留两者 |
| Cityscapes19 | [登录官网下载](https://www.cityscapes-dataset.com/downloads/) `leftImg8bit_trainvaltest.zip`、`gtFine_trainvaltest.zip` | 原包不含 `*_gtFine_labelTrainIds.png`，请单独备份或从多边形标注生成 |

### 数据目录与元文件

以下路径均从项目根目录开始。VOC2012 和 ScanNet 的压缩包可另存，图中标出建议归档位置。标有「生成」的文件可由下方步骤重建。

#### VOC20 / VOC21

将原包解压得到的 `VOCdevkit/VOC2012` 目录放置或链接到下图的 `VOC2012/`。两个基准共用 `SegmentationClass/`，通过配置决定是否评价背景。

```text
0 datasets/PASCAL-VOC-2012/
├── VOCtrainval_11-May-2012.tar             # 原包，可另存
└── VOC2012/                               # data_root
    ├── JPEGImages/<id>.jpg
    ├── SegmentationClass/<id>.png         # 语义 GT
    ├── ImageSets/
    │   ├── Segmentation/
    │   │   ├── train.txt
    │   │   ├── val.txt                    # 重建索引用此名单，1,449 张
    │   │   └── trainval.txt
    │   ├── Main/                          # 以下为其他任务划分
    │   ├── Action/
    │   └── Layout/
    ├── Annotations/<id>.xml               # 检测标注，算分不用
    └── SegmentationObject/<id>.png        # 实例标注，算分不用
```

#### PC-59 / PC-60

两套配置共用 `pcontext59/`。从头转换需完整的 4,998 张训练和 5,105 张验证标注。请使用 `trainval.tar.gz` 中的 MAT，`59_context_labels.tar.gz` 存放的是分类器预测。**划分取自 VOC2010 的 `ImageSets/Main/`，GT 取自 Context 的 `trainval/`。**

```text
0 datasets/pcontext59/                     # data_root
├── VOCtrainval_03-May-2010.tar             # 原图和划分
├── trainval.tar.gz                        # Context 标注和词表
├── pc59_mapping.json                      # 项目备份，原始 ID 到 59 类的映射
├── preprocess_pc59.py                     # 项目备份，转换和校验脚本
├── README_PC59.md                         # 项目备份，环境与恢复说明
├── VOCdevkit/VOC2010/
│   ├── JPEGImages/<id>.jpg                # 原包共 11,321 张，按名单选取
│   ├── ImageSets/
│   │   ├── Main/
│   │   │   ├── train.txt                  # 转换脚本读取
│   │   │   ├── val.txt                    # 转换脚本读取
│   │   │   └── trainval.txt
│   │   ├── Segmentation/                  # 以下为 VOC 自带划分和标注
│   │   ├── Action/
│   │   └── Layout/
│   ├── Annotations/
│   ├── SegmentationClass/                 # PC-59 和 PC-60 均不使用
│   └── SegmentationObject/
├── labels.txt                             # 原始类别词表
├── trainval/<id>.mat                      # 共 10,103 个 LabelMap
├── JPEGImages -> VOCdevkit/VOC2010/JPEGImages  # 生成，迁移时保留链接目标
├── Labels_59/<id>.png                     # 生成，两个基准共用的语义 GT
├── train.txt                              # 生成
├── val.txt                                # 生成，重建索引用此名单
└── preprocess_report.json                 # 生成，转换校验报告
```

#### ScanNet-25k / NYU40

使用[官方预处理的 25k 帧](https://kaldir.vc.in.tum.de/scannet_benchmark/documentation)。解压后确保场景目录直接位于 `data/scannet_frames_25k/` 内。将 v2 划分文件放进 `data/metadata/official/`，重建索引只读 `scannetv2_val.txt`。当前 `label/` 已采用 NYU40 编号，TSV 用于核对词表，无需再次映射。

```text
0 datasets/Scannet-25k/
├── scannet_frames_25k.zip                 # 原包，可另存
└── data/                                  # data_root
    ├── scannetv2-labels.combined.tsv      # 类别映射和 NYU40 名称
    ├── metadata/official/
    │   ├── scannetv2_train.txt
    │   ├── scannetv2_val.txt              # 重建索引用此名单，312 个场景
    │   └── scannetv2_test.txt
    └── scannet_frames_25k/<scene>/        # 如 scene0568_00
        ├── color/<frame>.jpg              # 如 000000.jpg
        ├── label/<frame>.png              # 同帧语义 GT
        ├── depth/<frame>.png              # 以下为附带数据，当前算分不用
        ├── instance/<frame>.png
        ├── pose/<frame>.txt
        ├── intrinsics_color.txt
        └── intrinsics_depth.txt
```

#### COCO-Stuff 171 / COCO-Object 81

两个基准共用 `raw/val2017/` 原图和 `raw/annotations/val2017/` 原始语义 PNG，分别生成两套 GT。下载时选同时包含 thing 和 stuff 的 **`stuffthingmaps_trainval2017.zip`**。只做验证集无需训练图像或 captions。

```text
0 datasets/COCO2017/                       # data_root
├── downloads/
│   ├── val2017.zip                        # 原始图像包
│   ├── stuffthingmaps_trainval2017.zip    # 原始语义标签包
│   └── DINOde-0a2c518/                    # 上表所列版本
│       ├── coco_stuff_processor.py
│       └── coco_object_processor.py
├── raw/
│   ├── val2017/<id>.jpg                   # 5,000 张，如 000000000139.jpg
│   ├── annotations/
│   │   ├── val2017/<id>.png               # 5,000 张原始标签
│   │   └── train2017/                     # 完整解压时附带，可省略
│   ├── DINOde_COCO_mapping.json           # 项目备份，用于核对映射
│   └── DINOde_COCO_mapping.csv            # 项目备份，用于逐类查阅
├── coco_stuff_processed/                  # 生成
│   ├── masks/val/<id>.png                 # Stuff GT
│   ├── coco_stuff_class_names.json        # 重建索引需核对类别表
│   └── coco_stuff_val.npy                 # DINOde 样本记录
└── coco_object_processed/                 # 生成
    ├── masks/val/<id>.png                 # Object GT
    ├── coco_object_class_names.json       # 重建索引需核对类别表
    └── coco_object_val.npy                # DINOde 样本记录
```

框架按 `1 preprocess/COCO2017/val2017.txt` 重建两套索引，不依赖 `.npy` 内的绝对路径。两份 `DINOde_COCO_mapping` 文件仅供校验，转换脚本自带映射。详见 [COCO2017 使用说明](calculate/README.md#coco2017)。

#### ADE20K_nb

将 `ADEChallengeData2016.zip` 解压到 `raw/`。直接读取验证集原始 PNG，保留全部 150 个语义类别，无需生成 `ade20k_processed/`。样本 ID 形如 `ADE_val_00000001`。

```text
0 datasets/ADE20K/
├── downloads/ADEChallengeData2016.zip     # 原包
└── raw/ADEChallengeData2016/              # data_root
    ├── objectInfo150.txt                  # Idx 与 Name 定义语义类别顺序
    ├── sceneCategories.txt                # 选取首列以 ADE_val_ 开头的 2,000 个 ID
    ├── images/
    │   ├── training/                      # 训练集不参与评估
    │   └── validation/<id>.jpg
    └── annotations/
        ├── training/
        └── validation/<id>.png            # 0 忽略，1..150 为有效类别
```

#### Cityscapes19

两个压缩包只需解压各自的 `val/` 部分，保留城市子目录。验证集包含 frankfurt、lindau、munster 共 500 帧。`<id>` 形如 `frankfurt_000000_000294`。

```text
0 datasets/Cityscapes/
├── downloads/
│   ├── leftImg8bit_trainvaltest.zip
│   └── gtFine_trainvaltest.zip
└── raw/                                    # data_root
    ├── leftImg8bit/val/<city>/<id>_leftImg8bit.png
    └── gtFine/val/<city>/
        ├── <id>_gtFine_polygons.json      # 生成 trainId 标注所需
        ├── <id>_gtFine_labelIds.png       # 原始 ID
        ├── <id>_gtFine_color.png
        ├── <id>_gtFine_instanceIds.png
        └── <id>_gtFine_labelTrainIds.png  # 生成，评估读取此文件
```

### 从原包生成 GT

VOC2012、ScanNet-25k 和 ADE20K 解压后即可使用语义标签。Pascal Context、COCO2017 和 Cityscapes 如已有上图的处理结果，可跳过转换。以下命令分别从项目根目录执行，仅用于在新目录中恢复数据。

<details>
<summary>Pascal Context · 解压两份原包并运行转换脚本</summary>

将两个原包和三个备份文件放进同一个 `pcontext59/` 目录。**请复制 `preprocess_pc59.py` 文件本身**，脚本按自身的真实路径定位数据。可以链接整个数据目录，单独链接脚本会让它读写链接目标所在的目录。

按 `README_PC59.md` 准备支持软链接的环境。本项目使用 Python 3.10、NumPy 1.26.4、SciPy 1.15.3 和 Pillow 12.3.0。脚本会校验完整划分并生成 `JPEGImages` 链接、`Labels_59/` 和转换报告。

```bash
cd "0 datasets/pcontext59"
tar -xf VOCtrainval_03-May-2010.tar
tar -xzf trainval.tar.gz
python -u preprocess_pc59.py
```

首次在空目录恢复时，末行应包含 `created=10103`。若显示 `verified_existing=10103`，说明脚本复用了已有标签，请核对实际输出目录。

</details>

<details>
<summary>COCO2017 · 只解压验证集并调用两份 DINOde 脚本</summary>

本项目使用 Python 3.10、NumPy 1.26.0、Pillow 10.0.1 和 tqdm 4.66.1。两个 ZIP 内都带有 `val2017/`，分别解压到 `raw/` 和 `raw/annotations/`。Stuff 脚本的命令行入口会先处理训练集，下面直接调用函数并指定 `val`。缺少 `captions_val2017.json` 的提示不影响分割 GT。

```bash
cd "0 datasets/COCO2017"
mkdir -p raw/annotations
unzip -n downloads/val2017.zip -d raw
unzip -n downloads/stuffthingmaps_trainval2017.zip 'val2017/*' -d raw/annotations
PYTHONPATH=downloads/DINOde-0a2c518 python -B - <<'PY'
from pathlib import Path
from coco_stuff_processor import process_coco_stuff
from coco_object_processor import process_coco_object

root = Path.cwd()
raw = str(root / "raw")
process_coco_stuff(raw, str(root / "coco_stuff_processed"), "val")
process_coco_object(raw, str(root / "coco_object_processed"), "val")
PY
```

</details>

<details>
<summary>Cityscapes19 · 从验证集多边形生成 trainId 标注</summary>

仅在全新目录执行，[官方脚本](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/preparation/createTrainIdLabelImgs.py) 会覆盖已有的 `labelTrainIds`。本项目使用 `cityscapesScripts==2.3.0` 和 `Pillow==12.3.0` 验证了全部 500 张 PNG。直接对原包的 `labelIds` 换编号会产生像素差异。

```bash
cd "0 datasets/Cityscapes"
unzip -n downloads/leftImg8bit_trainvaltest.zip 'leftImg8bit/val/*' -d raw
unzip -n downloads/gtFine_trainvaltest.zip 'gtFine/val/*' -d raw
CITYSCAPES_DATASET="$PWD/raw" python -m cityscapesscripts.preparation.createTrainIdLabelImgs
```

</details>

### 基准配置与迁移自检

| 基准 | 验证样本 | 配置文件（`calculate/configs/` 下） | 索引目录（`1 preprocess/` 下，均含 `val_index.json`） |
| --- | ---: | --- | --- |
| VOC20 | 1,449 | `voc2012-VOC20.json` | `PASCAL-VOC-2012-VOC20/` |
| VOC21 | 1,449 | `voc2012.json` | `PASCAL-VOC-2012/` |
| PC-59 | 5,105 | `pcontext59.json` | `pcontext59/` |
| PC-60 | 5,105 | `pcontext60.json` | `pcontext60/` |
| ScanNet NYU40 | 5,436 帧 | `scannet25k.json` | `Scannet-25k/` |
| COCO-Stuff 171 | 5,000 | `coco_stuff171.json` | `COCO2017/coco_stuff171/` |
| COCO-Object 81 | 5,000 | `coco_object81.json` | `COCO2017/coco_object81/` |
| ADE20K_nb | 2,000 | `ade20k_nb.json` | `ADE20K_nb/` |
| Cityscapes19 | 500 | `cityscapes19.json` | `cityscapes19/` |

**迁移后直接复用固定索引。** 在项目根目录用 `datasetProcess` 环境自检首张 GT。将示例配置换成目标基准的配置，去掉 `--limit 1` 可检查全集。自检通过时 mIoU 为 1.0。

```bash
python calculate/eval.py --config calculate/configs/coco_stuff171.json \
  --gt-as-prediction --limit 1 --metrics miou
```

<details>
<summary>需要重建固定索引时展开</summary>

从项目根目录运行 `python "1 preprocess/<脚本路径>" --config calculate/configs/<配置文件>`。同一脚本可以配合不同配置生成各自的索引。仅更换机器或存储位置时，直接复用原索引即可。

| 基准 | 脚本路径 | 验证名单或类别表 |
| --- | --- | --- |
| VOC20 / VOC21 | `PASCAL-VOC-2012/prepare.py` | `ImageSets/Segmentation/val.txt` |
| PC-59 / PC-60 | `pcontext59/prepare.py` | `pcontext59/` 根目录的 `val.txt` |
| ScanNet NYU40 | `Scannet-25k/prepare.py` | `metadata/official/scannetv2_val.txt` |
| COCO-Stuff / Object | `COCO2017/prepare.py` | 脚本旁的 `val2017.txt` 和对应的 `*_class_names.json` |
| ADE20K_nb | `ADE20K_nb/prepare.py` | `sceneCategories.txt` 和 `objectInfo150.txt` |
| Cityscapes19 | `cityscapes19/prepare.py` | 脚本旁的 `val.txt`，按城市和帧名排序 |

固定索引记录每张 GT 的 SHA-256。重新生成 PNG 后若校验值变化，请先核对样本、像素和类别顺序，再用 `--overwrite` 更新受影响的索引。

</details>

## OVSS指标统计框架使用说明

**配置定义词表和映射，`data.py` 统一 GT，模型适配端对齐预测，指标模块负责计算。**本框架离线读取已保存的预测，不运行模型推理。

| 配置字段 | 含义 |
| --- | --- |
| `classes[i]` | 评价 ID `i` 的类别名称，也是模型 OV 候选词表的来源 |
| `text_classes[i]`（可选） | 同一类别的文本别名，顺序与 `classes` 一致 |
| `source_label_ids[i]` | 磁盘 GT 中对应类别 `i` 的编号，仅用于 GT 映射 |
| `source_ignore_ids` | 磁盘 GT 的忽略编号；没有忽略区域时可为空 |
| `ignore_index` | 当前统一为 `-1`；读取后的 GT 为 `int32`，有效类别为 `0..C-1` |

**GT 与预测通过两条路径对齐。**以 ScanNet 的 wall 为例：

```text
GT：原始 PNG 的 wall=1 → data.py 按配置映射 → 评价 wall=0
预测：模型 wall 通道=0 → 按类别通道取 argmax → 评价 wall=0
```

模型使用配置中的有序词表推理，且输出通道顺序保持一致时，**argmax 得到的通道索引已经是评价 ID，可直接保存；不要再按 `source_label_ids` 转换一次。**若模型重新排序类别、增加背景通道或将同义词作为独立通道输出，先在模型适配端整理为配置定义的类别与顺序。有效背景类正常计分；ignore 表示不作为类别评价的区域，不能与背景混同。

实际使用步骤：

1. **选配置与固定索引**：使用 `calculate/configs/` 中对应数据集的 JSON；按其 `index` 读取验证样本，不自行扫描预测目录决定评价范围。
2. **推理并导出**：每张预测为 `H×W` 整数类别 PNG，值为 `0..C-1`；尺寸和空间位置与 GT 一致，保存到 `预测根目录 / 索引中的 prediction`。不要保存 RGB 可视化图；真实预测不输出 `-1`。编号超过 255 时使用 16 位 PNG，避免 uint8 截断。
3. **先小批量算分，再全量评估**：在项目根目录、`datasetProcess` 环境下执行下面命令；核对后去掉 `--limit 5`。更换模型时复用配置和索引，只更换预测目录。

```bash
python calculate/eval.py \
  --config calculate/configs/pcontext59.json \
  --pred-dir /你的模型预测目录 \
  --limit 5 --metrics all

# 例如使用其他模型的预测结果来进行指标评估（以DINOde在VOC21和PContext60基准下的全量预测结果为例）
python calculate/eval.py \
  --config calculate/configs/voc2012.json \
  --pred-dir /home/lei/projects/projDINOde/DINOde/data/preds/dinode_voc21_th023 \
  --metrics all

python calculate/eval.py \
  --config calculate/configs/pcontext60.json \
  --pred-dir /home/lei/projects/projDINOde/DINOde/data/preds/context60_framework_th008 \
  --metrics all
```

结果保存在终端提示的 `calculate/runs/<本次运行>/`：`config.json` 记录词表、映射和样本范围，`per_class.csv` 查看逐类 IoU/BoundaryIoU/BF，`metrics.json` 查看完整计数与汇总。数据层映射只改变 GT 编号，不改变像素位置或区域形状；指标比较的是相同语义类别的 GT 与预测区域。

新增数据集时，补充配置和 `prepare.py` 生成固定索引；只有原始标注格式不符合读取要求时，才另做格式转换。详细约定与回归调试见 [calculate/README.md](calculate/README.md)。

## 目录一眼看懂

```text
本工作空间/
├── README.md                  目录导航：先看这份⭐
├── 0 datasets/                    原图和语义 GT，目录结构见上文
├── 1 preprocess/                  各基准的固定验证索引和索引生成脚本
├── calculate/                     统一评估入口
│   ├── configs/                   各基准的数据根目录、索引路径、词表和映射
│   ├── data.py                    读取名单、真值和预测，把标签编号对应起来
│   ├── metrics.py                 根据预测与真值计算分数，附带算法自检
│   ├── eval.py                    启动入口：把读取、计算、保存串起来
│   ├── requirements.txt           需要安装的 Python 包清单
│   ├── README.md                  详细说明：运行命令、标签约定、指标定义
│   ├── runs/                      结果区：每次运行单独保存一个文件夹
│   │   └── <一次运行>/
│   │       ├── config.json        本次用了什么设置、命令和环境
│   │       ├── run.log            运行到哪里，以及出错时的提示
│   │       ├── metrics.json       总分和完整统计结果
│   │       └── per_class.csv      每个类别的分数，可用表格软件查看
│   └── __pycache__/               Python 自动生成的缓存，日常不用管
├── test/                          学习与检查：从一张 VOC 图片理解数据读取
│   ├── tutoring/                  增量小课：数据读取、指标原理、单张与多张评估
│   ├── read_voc.py                单张预览、全集检查、VOC20 前景类别统计
│   ├── README.md                  分步操作及 data.py 调用说明
│   └── outputs/                   示例图片、检查结果和类别统计报告
├── third_party/                   第三方源码与算法迁移教学
│   ├── boundary-iou-api/          官方 Boundary IoU 实现，供阅读与调用
│   ├── MXNetSeg/                  数据集目录、标签映射及预处理参考源码
│   ├── MXNetSeg_REFERENCE.md      源码核查、协议差异与逐步迁移方案
│   └── tutoring/                  方块实验、语义边界适配与项目指标对照
└── .vscode/                       VS Code 编辑器设置，和算分逻辑无关
```

其他隐藏目录 `.git/`、`.agents/`、`.codex/`、`.aws/` 是工作环境的辅助目录，不属于本实验的数据处理与算分流程，日常评估不用操作。

## 这些目录怎么配合

1. **先定名单**：各数据集的 `prepare.py` 生成 `val_index.json`，记下图片路径、对应真值路径及预测文件名。名单已经生成，日常换模型不需要重建。
2. **模型生成预测**：DeCLIP、CorrCLIP 后续各自导出预测 PNG。当前工作空间尚未接入模型推理，预测目录由运行命令指定。
3. **统一算分**：运行 `calculate/eval.py`，按照 `configs/` 的设置读取名单和预测，交给 `metrics.py` 计算。
4. **查看结果**：进入本次 `runs/` 子目录，看总分、逐类分数或日志。

**预处理目录保存的是名单，不是另一份数据集。**真值仍引用原始标签文件；ScanNet 的类别编号在读取时转换，原始 PNG 不改写。

## 平时要做什么，就看哪里

| 想做的事 | 对应位置 |
| --- | --- |
| 从一张图理解 RGB、GT 和 data.py | [test/README.md](test/README.md) |
| 确认评估哪些图片、真值在哪里 | 对应数据集的 `val_index.json` |
| 修改数据路径、查看类别与提示词汇 | `calculate/configs/`；ScanNet 词汇见 `text_classes` |
| 开始评估或只调试一张图 | `calculate/eval.py`，命令见[详细说明](calculate/README.md#运行方式) |
| 排查标签读取或编号映射 | `calculate/data.py` |
| 查看指标怎么算、运行算法自检 | `calculate/metrics.py` |
| 理解官方 Boundary IoU 如何迁移到 OVSS | [third_party/tutoring/README.md](third_party/tutoring/README.md) |
| 参考 MXNetSeg 扩展数据集预处理 | [third_party/MXNetSeg_REFERENCE.md](third_party/MXNetSeg_REFERENCE.md) |
| 看总体分数／某一类分数／报错原因 | 本次运行的 `metrics.json`／`per_class.csv`／`run.log` |

`configs/` 是**运行前使用的设置**；`runs/` 内的 `config.json` 是**运行时保存的设置记录**，用于回查实验。

现有结果中，`scannet25k_val40_*` 使用当前 40 类；`scannet25k_gt_selfcheck_*` 是旧 20 类的历史记录。名称含 `selfcheck` 的结果都来自“真值与自身比较”，用于检查程序，**不代表模型成绩**。

当前统一使用 conda 环境 **`datasetProcess`**。完整使用方法见 [calculate/README.md](calculate/README.md)。

## 标签映射逻辑（后续模型复现、推理时要匹配）
⭐各基准由 `calculate/configs/` 定义类别及磁盘编号映射，`data.py` 统一输出 int32 标签（有效 ID 0..C-1、ignore=-1）。模型预测采用同序的有效 ID。PC-59 原始标注转换见数据集内 README_PC59.md，固定验证索引生成见 `1 preprocess/pcontext59/prepare.py`。

两条路径最终对齐为：
```
GT：原始 wall=1 ──data.py──→ 评价 wall=0
预测：wall 通道=0 ──argmax──→ 评价 wall=0
```
最方便的约定就是：
- 用 config["classes"]，或同序的 text_classes，构造模型候选词汇。
- 确认模型没有额外插入背景通道、重新排序，或把多个同义词作为独立类别输出。
- 最终保存评价 ID 0..C-1，并恢复到 GT 的尺寸和空间位置。
满足这些条件，标签格式和语义对应关系就符合框架要求；无需模型预测和 GT 各自再做一遍相同的原始编号映射。

## 模型复现后评估：标签编号速查

**通用规则：`source_label_ids[i] → 评价 ID i → classes[i]`。**`classes` 的顺序保持不变；`data.py` 在读取 GT 时转换编号，不改变像素区域。`source_ignore_ids` 中的编号统一转为 `-1`。

| 当前数据集 | GT 有效编号：磁盘 → 评价 | GT ignore：磁盘 → 评价 |
| --- | --- | --- |
| VOC20 | `1..20 → 0..19` | `0、255 → -1` |
| VOC21 | `0..20 → 0..20`，0 为有效背景 | `255 → -1` |
| ScanNet NYU40 | `1..40 → 0..39`，减 1 | `0 → -1` |
| PC-59 PNG | `1..59 → 0..58`，减 1 | `0 → -1` |
| PC-60 PNG | `0..59 → 0..59`，0 为有效背景 | 无 |
| COCO-Stuff 171 | `0..170 → 0..170`，0 为 person | `255 → -1` |
| COCO-Object 81 | `0..80 → 0..80`，0 为有效背景 | 无 |
| ADE20K_nb | `1..150 → 0..149`，0 为 wall，149 为 flag | `0 → -1` |
| Cityscapes19 | `0..18` 保持不变，0 为 road，18 为 bicycle | `255 → -1` |

“不变或减 1”只是当前配置的结果，不是写死的规则。例如新数据集 `source_label_ids=[7,23,300]`，仍会按顺序映射成评价 ID `[0,1,2]`。

**模型预测直接输出评价 ID，不要再按 `source_label_ids` 转回原始 GT 编号：**

```text
配置词表 classes（或同序的 text_classes）→ 模型同序类别通道 → argmax → 预测 0..C-1
磁盘 GT → data.py 按配置映射 → GT 0..C-1，ignore=-1
```

评估前核对：预测值 `i` 是否代表 `classes[i]`，尺寸和空间位置是否与 GT 一致，文件是否按固定索引命名。模型通道顺序不同时，先在模型适配端转换为评价 ID；真实预测不输出 ignore。指标模块直接比较对齐后的区域，无需为不同数据集修改计算公式。
