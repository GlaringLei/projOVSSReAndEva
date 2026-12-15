# OVSS 实验工作空间

本项目目前负责：**固定评估样本，把模型预测与真值逐像素比较，保存统一的评价结果。**

除 `0 datasets/` 外，主要记住三个位置：**`1 preprocess/` 定名单，`calculate/` 算分，`calculate/runs/` 看结果。**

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

### 推荐的数据集结构（按当前工作空间）

当前使用 **PASCAL VOC 2012、ScanNet-25k 和 Pascal Context-59**。建议保持下面的目录层级，与现有配置和固定索引直接对应。数据可以实际存放在其他磁盘，通过软链接接入 `0 datasets/`；当前 `PASCAL-VOC-2012/VOC2012`、`Scannet-25k/data` 和 `pcontext59` 都是这样的入口。换机器时重新建立链接或放入实际目录即可，无需沿用本机的绝对路径。

下图列出当前评估和数据复现相关的主要内容，其他原有文件可以继续保留。

```text
0 datasets/
├── PASCAL-VOC-2012/
│   └── VOC2012/                         # voc2012.json 的 data_root
│       ├── JPEGImages/                  # 原始 RGB：<id>.jpg
│       ├── SegmentationClass/           # 语义 GT：<id>.png
│       └── ImageSets/
│           └── Segmentation/
│               ├── train.txt
│               ├── val.txt              # 当前验证名单来源
│               └── trainval.txt
├── Scannet-25k/
│   └── data/                            # scannet25k.json 的 data_root
│       ├── metadata/
│       │   └── official/
│       │       ├── scannetv2_train.txt
│       │       ├── scannetv2_val.txt     # 当前验证场景名单来源
│       │       └── scannetv2_test.txt
│       └── scannet_frames_25k/
│           └── <scene>/                 # 如 scene0568_00
│               ├── color/<frame>.jpg    # 如 000000.jpg
│               └── label/<frame>.png    # 同帧的 NYU40 语义 GT
└── pcontext59/                          # pcontext59.json 的 data_root
    ├── VOCtrainval_03-May-2010.tar       # 核心备份：原始 VOC2010 图片和划分
    ├── trainval.tar.gz                  # 核心备份：原始 Context MAT 标注和词表
    ├── pc59_mapping.json                # 核心备份：已核对的 59 类映射
    ├── preprocess_pc59.py               # 核心备份：GT 转换及校验脚本
    ├── README_PC59.md                   # 核心备份：环境、转换和复现说明
    ├── VOCdevkit/VOC2010/               # 从 VOC2010 原始包解压
    ├── trainval/                        # 从 Context 原始包解压，含 <id>.mat
    ├── labels.txt                      # 从 Context 原始包解压的原始类别词表
    ├── JPEGImages/                     # 相对链接 → VOCdevkit/VOC2010/JPEGImages
    ├── Labels_59/                      # 转换后的语义 GT：<id>.png
    ├── train.txt                       # 4,998 张，来自 VOC2010 ImageSets/Main
    ├── val.txt                         # 5,105 张，来自 VOC2010 ImageSets/Main
    └── preprocess_report.json          # 转换与校验报告，由脚本生成
```

三个数据集与框架的对应关系如下；表中的路径都相对于工作空间根目录，验证数量以当前已保存的 `val_index.json` 为准。

| 数据集 | 配置文件（位于 `calculate/configs/`） | `data_root` | 固定验证索引 | 当前验证数量 |
| --- | --- | --- | --- | --- |
| VOC2012 | `voc2012.json` | `0 datasets/PASCAL-VOC-2012/VOC2012` | `1 preprocess/PASCAL-VOC-2012/val_index.json` | 1,449 张 |
| ScanNet-25k | `scannet25k.json` | `0 datasets/Scannet-25k/data` | `1 preprocess/Scannet-25k/val_index.json` | 5,436 帧 |
| PC-59 | `pcontext59.json` | `0 datasets/pcontext59` | `1 preprocess/pcontext59/val_index.json` | 5,105 张 |

**VOC2012 与 ScanNet-25k：保留现有数据布局即可。** VOC 使用 `SegmentationClass/`，不使用实例标注 `SegmentationObject/`；GT 的 `0..20` 为有效类别（包含背景），`255` 为忽略。ScanNet 使用验证场景内的 `color/` 和 `label/`；当前 25k 数据的 `label/` 已是 NYU40 编号，`1..40` 为有效类别、`0` 为忽略，读取时映射到评价 ID `0..39`。其他深度、位姿、实例数据和本地实验子目录可原样保留，当前语义指标评估不读取它们。

**PC-59：核心文件和数据已另行打包上传网盘，恢复时按上述结构放置。** 从头重建需要保留图中标注“核心备份”的五个文件；下载后按包内 `README_PC59.md` 配置转换依赖，在数据集目录解压两个原始包，再运行 `preprocess_pc59.py`，即可生成图片入口、`Labels_59/`、训练/验证名单和校验报告。若已恢复完整的生成数据，可直接复用；移动目录时须同时保留 `VOCdevkit/VOC2010/`，确保 `JPEGImages` 的相对链接有效。

PC-59 的 GT 是 `Labels_59/` 中转换后的 PNG：`1..59` 为有效类别、`0` 为忽略，评估读取时映射到 `0..58`。不要用 VOC 的 `SegmentationClass/` 或 `ImageSets/Segmentation/` 替代 Context 的 GT 和名单。`59_context_labels.tar.gz` 是作者模型预测包，不是 GT，也不是本项目恢复数据所需的文件。

**接回工作空间时：**先确认三个配置中的 `data_root` 能访问上述目录，再复用 `1 preprocess/` 中的固定索引。只迁移存储位置、文件内容未变时，无需重新生成索引；若重新转换 PC-59 导致 GT 文件 SHA-256 与旧索引不一致，应先核对标签和名单，再通过对应 `prepare.py --overwrite` 显式更新索引。`preprocess_report.json` 是数据转换报告，不能替代评估用的 `val_index.json`。

`0 datasets/` 已由根目录 `.gitignore` 忽略，克隆代码仓库不会同时取得数据或这些软链接；数据通过原始数据包或网盘备份单独恢复，仓库保留评估配置、索引生成脚本和固定索引。

## 目录一眼看懂

```text
本工作空间/
├── README.md                  目录导航：先看这份⭐
├── 0 datasets/                数据集（需要手动配置，可以是软链接，结构自定义，只要配置索引json）（0）
│   ├── PASCAL-VOC-2012/       准备对应的数据集和GT（数据集的预处理需在对应数据集目录下完成）
|   |   |——...                 预处理包括：清楚数据集原生标签映射规则，对应数据集配置json需要
│   ├── Scannet-25k/               
│   └── pcontext59/                
├── 1 preprocess/                  准备“评估名单”，确定用哪些图片、对应哪张真值（2）
|   |                          （有了索引、模型按照configs的词表和映射规则推理、预测index整理输出）
│   ├── PASCAL-VOC-2012/           VOC 专用的名单生成脚本和名单
│   │   ├── prepare.py             按官方验证集划分生成名单
│   │   └── val_index.json         已生成的固定名单，评估时直接读取
│   ├── Scannet-25k/               ScanNet 专用的名单生成脚本和名单
│   │   ├── prepare.py             选出官方验证场景中的帧，生成名单
│   │   └── val_index.json         已生成的固定名单，保留完整 NYU40 类别信息
│   └── pcontext59/                PC-59 验证索引生成入口和 5,105 张固定名单
├── calculate/                     多个数据集共用的“算分工具”
│   ├── configs/                   设置区：数据在哪里、有哪些类别、按什么规则算分（1）
│   │   ├── voc2012.json           VOC 的设置：21 类，包含背景
│   │   ├── scannet25k.json        ScanNet 的设置：完整 NYU40，40 类
│   │   └── pcontext59.json        Pascal Context 的设置：59 类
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
⭐当前三个数据集由 `calculate/configs/` 定义类别及磁盘编号映射，`data.py` 统一输出 int32 标签（有效 ID 0..C-1、ignore=-1）；模型预测采用同序的有效 ID。PC-59 原始标注转换见数据集内 README_PC59.md，固定验证索引生成见 `1 preprocess/pcontext59/prepare.py`。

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
| VOC2012 | `0..20 → 0..20`，不变，保留背景类 | `255 → -1` |
| ScanNet NYU40 | `1..40 → 0..39`，减 1 | `0 → -1` |
| PC-59 PNG | `1..59 → 0..58`，减 1 | `0 → -1` |

“不变或减 1”只是当前配置的结果，不是写死的规则。例如新数据集 `source_label_ids=[7,23,300]`，仍会按顺序映射成评价 ID `[0,1,2]`。

**模型预测直接输出评价 ID，不要再按 `source_label_ids` 转回原始 GT 编号：**

```text
配置词表 classes（或同序的 text_classes）→ 模型同序类别通道 → argmax → 预测 0..C-1
磁盘 GT → data.py 按配置映射 → GT 0..C-1，ignore=-1
```

评估前核对：预测值 `i` 是否代表 `classes[i]`，尺寸和空间位置是否与 GT 一致，文件是否按固定索引命名。模型通道顺序不同时，先在模型适配端转换为评价 ID；真实预测不输出 ignore。指标模块直接比较对齐后的区域，无需为不同数据集修改计算公式。
