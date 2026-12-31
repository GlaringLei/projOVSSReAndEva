# OVSS 数据索引与统一评价

想先了解各目录是做什么的，请看[工作空间目录说明](../README.md)。本页保留具体运行命令与评价口径。

想实际读一张 VOC 图片、观察 GT 并统计验证集类别分布，请看 [test 下的数据读取示例](../test/README.md)。

按第三方迁移方案 V2 实现的 **Boundary IoU 独立入口**见 [third_party_process/scripts/README.md](third_party_process/scripts/README.md)：支持直接给定 GT/预测文件、NumPy 数组和固定验证集评估。总入口 `--metrics all` 现已复用同一个 `BoundaryIoUEvaluator`，保留 ignore 邻近轮廓。旧 `metrics.Evaluator` 的 Boundary IoU 仅保留在历史实现中，不再作为总入口的边界得分。

区域 IoU/mIoU 现默认调用 MMSegmentation 官方接口，新增 `IoU_eval.py` 及官方/历史对照模式，详见 [区域指标实现和测试](third_party_process/scripts/README.md#区域-iou--mioummsegmentation)。核心调用链为 `eval.py → scripts/IoU_eval.py → scripts/IoU_statistics.py`（多指标模式通过 `metrics.MetricEvaluator` 组合；共享 `evaluation_run.py` 调用 `data.py` 并保存结果）。原 `metrics.Evaluator` 保留用于历史结果对照。

当前支持 **VOC2012 Segmentation val（21 类或 20 类）**、**ScanNet-25k v2 val 场景帧（NYU40，40 类）**、**Pascal Context val（PC-59 或 PC-60，5,105 张）**、**COCO val2017（Stuff 171 类或 Object 81 类，5,000 张）**、**ADE20K_nb（150 类，2,000 张）** 和 **Cityscapes19（19 类，500 张）**。只评价 2D 语义标签，不读取实例标签、深度或训练集。


## 统一标签接口（2026-12-11）

**JSON 定义词表/映射，data.py 统一 GT，模型适配端对齐预测，指标模块只计算。**

- `classes[i]` 是评价 ID/模型通道 i 的类别名称，也是模型 OV 词表来源；如配置有 `text_classes`，它是同序的文本别名，不改变 ID。
- `source_label_ids[i]` 是本配置读取的磁盘 GT 编号，不是预测编号。PC-59 配置读取 Labels_59 PNG，故使用 1..59；原始 MAT ID 仅记录在 label_vocabulary 中。
- `source_ignore_ids` 明确磁盘忽略值：VOC 为 [255]，ScanNet/PC59 为 [0]；与评价类别来源不重叠。声明此字段时，加载器检查二者恰好覆盖 allowed_source_ids，防止静默遗漏类别。
- 当前配置均使用 `ignore_index=-1`，`data.py` 输出有符号 `int32`。255 没有全局特殊含义。
- 预测仍为同序的 0..C-1；模型适配端负责类别顺序、尺寸和位置。真实预测不输出 ignore，GT 自评使用独立开关。
- PC-59 配置位于 `configs/pcontext59.json`；通过 `python "1 preprocess/pcontext59/prepare.py"` 建立固定索引。模型预测为 `<id>.png`，按 val_index.json 逐项对应。

回归结果：[ignore_minus1_regression_20261211/regression_report.json](runs/ignore_minus1_regression_20261211/regression_report.json)。两组历史 VOC 扰动实验（各 5 张）的输入 SHA-256 与历史记录一致，所有逐类计数、分数和汇总完全一致；仅计时和 ignore 表达不参与比较。miou/boundary/bf 单项与 all 一致；三个数据集各 3 张 GT 自评通过，区域指标同时检查官方/历史后端一致性。自评不代表模型成绩，PC-59 未进行全量模型评价。

在 datasetProcess 环境下，从项目根目录复现（输出目录必须不存在）：

```bash
python -B -m unittest discover -s calculate/tests -p 'test_*.py' -v
python -B calculate/metrics.py --self-check
python calculate/tests/regression_ignore.py --output calculate/runs/ignore_minus1_regression_new
```

## eval.py 做了什么

**`eval.py` 是离线评估的总入口：拿模型已经输出的预测标签，与固定名单中的 GT 比较，再保存分数。**它不运行模型、不训练，也不需要读取 RGB 原图。

```text
选择数据集与样本范围 → data.py 读取 GT/预测 → metrics.py 累计统计 → 保存本次结果
```

1. 读配置与固定索引，选单张、前 N 张或全集。
2. 检查 GT 校验值、标签编号、预测是否齐全及尺寸是否一致。
3. 逐图调用 `Evaluator.update(pred, gt)`，最后调用一次 `result()`，计算总体及逐类指标。
4. 在 `runs/<本次运行>/` 保存设置记录 `config.json`、过程 `run.log`、总分 `metrics.json`、逐类表 `per_class.csv`。

**没有预测时**可用 `--gt-as-prediction` 检查程序；这得到的是自评分数，不是模型性能。想从代码理解累计过程，见 [metrics 分步教程](../test/tutoring/metrics_guide.md)。

## 目录与数据流

```text
0 datasets/                       原始数据的现有链接，不修改
1 preprocess/
  PASCAL-VOC-2012/
    prepare.py                    按官方 val.txt 顺序建立索引
    val_index.json                固定图像、GT、预测文件名和 GT 校验值
  Scannet-25k/
    prepare.py                    按官方验证场景顺序、帧文件名顺序建立索引
    val_index.json
calculate/
  configs/                        各数据集的路径、类别映射、评价参数
  data.py                         读取索引、GT 与预测，统一标签 ID
  metrics.py                      指标累计及人工案例自检
  eval.py                         单张、小批量、全量评估入口
  runs/<run_id>/                  配置快照、日志、总体与逐类指标
```

数据流：`原始数据 → prepare.py → 固定索引 → data.py → metrics.py → runs/`。

索引的每条记录包括 `id / image / gt / prediction / gt_sha256`。图像和 GT 路径相对配置中的 `data_root`；预测路径相对命令行的 `--pred-dir`。配置中的数据路径和索引路径相对**项目根目录**，与启动命令的位置无关。

**真值直接引用原始 PNG，不复制、不重新编码。**读取时执行配置里的类别映射，得到与预测一致的评估标签；VOC 调色板 PNG 必须读取像素索引，不能转成 RGB。索引保存 GT 文件的 SHA-256，评估时核对，防止标签在不同实验间悄悄改变；这不是额外的数据集质量验证报告。

## 固定标签约定

| 数据集 | 使用的划分与语义 GT | 评价 ID |
| --- | --- | --- |
| VOC2012 | `ImageSets/Segmentation/val.txt`；`SegmentationClass/<id>.png` | 0 为背景，1–20 为前景；磁盘 255 → 内部 -1；主指标含背景 |
| ScanNet-25k | `metadata/official/scannetv2_val.txt` 中所有场景的 25k 帧；`scene/label/<frame>.png` | 完整原始 NYU40 ID 1–40 对应评价 ID 0–39（减 1）；原始 0 忽略为 -1；没有额外背景类 |
| Pascal Context PC-59 | 数据集根目录 val.txt；Labels_59/<id>.png | PNG 1..59 → 评价 0..58，PNG 0 → -1；不评价背景 |
| COCO-Stuff 171 | `coco_stuff_processed/masks/val/<id>.png` | 0..170 保持不变，0 为 person，255 → -1 |
| COCO-Object 81 | `coco_object_processed/masks/val/<id>.png` | 0 为背景，1..80 为物体，全部计分，磁盘无忽略值 |
| ADE20K_nb | `annotations/validation/<id>.png` | 1..150 → 0..149，磁盘 0 → -1，无背景通道 |
| Cityscapes19 | `gtFine/val/<city>/<id>_gtFine_labelTrainIds.png` | 0..18 保持不变，0 为 road，255 → -1 |

ScanNet 25k 的 `label` 已是 NYU40 编码，**不再用 TSV 做 raw-ID → NYU40 转换**。当前恢复为本项目 **val40** 协议，所有 40 个语义类别均保留。此前 val20 是 ScanNet 官方 benchmark 的 20 类筛选，与 VOC 类别无关；旧 val20 结果单独保留，不能与 val40 或官方 test 成绩混用。依据：[ScanNet 数据及类别说明](https://kaldir.vc.in.tum.de/scannet_benchmark/documentation)、[官方评估类别 ID](https://github.com/ScanNet/ScanNet/blob/master/BenchmarkScripts/3d_evaluation/evaluate_semantic_label.py)。

真实预测必须是单通道/调色板整数 PNG，像素是连续的**评价 ID**。VOC 命名为 `<id>.png`，ScanNet 为 `<scene>/<frame>.png`。ScanNet 模型若输出原始 NYU40 ID，必须在模型适配端将 1–40 减 1。评价 ID 0 在 ScanNet 表示 wall，在 VOC20 和 PC-59 表示 aeroplane，在 VOC21 和 PC-60 表示 background。区域指标在有效 GT 像素上拒绝越界预测，V2 边界适配器进一步要求真实预测整张图都是有效类别，即使 GT 为 ignore 也不能预测 -1。

[模拟器](third_party_process/tests/README.md)导出的新版目录在 `simulation.json` 中标记 `gt-ignore-mask-v1`。使用 `--pred-dir` 读取该目录时，框架还原并核对模拟图与 GT 的 ignore 位置，将结果标记为 `simulation`。这类测试使用了 GT 的有效区域，不能当作真实模型成绩。

## COCO2017

两套配置的 `data_root` 都是 `0 datasets/COCO2017`。图像来自 `raw/val2017/<id>.jpg`，GT 直接引用 DINOde 处理后的单通道 PNG。请勿对这些 PNG 再应用 `raw/DINOde_COCO_mapping.json`。

- **Stuff** 的前 80 类为物体，后 91 类为 stuff。读取时只将 `255` 转为 `-1`。真实预测在整张图上都要输出 `0..170`，包括 GT 忽略位置。现有 Boundary IoU V2 会保留这些位置上的预测边界。
- **Object** 的 `1..80` 对应 Stuff 的 `0..79`。DINOde 已将 stuff 区域和原始未标注像素合并为背景 `0`。背景参与指标，全部 48 张纯背景图均保留。

模型按所选配置的 `classes` 顺序导出类别 ID。两套预测分别平铺存放，例如 `preds/my_model/coco_stuff171/000000000139.png` 和 `preds/my_model/coco_object81/000000000139.png`。从项目根目录执行以下命令可评估各自的前 5 张，去掉 `--limit 5` 即可评估全集。

```bash
python calculate/eval.py --config calculate/configs/coco_stuff171.json \
  --pred-dir preds/my_model/coco_stuff171 --limit 5 --metrics all
python calculate/eval.py --config calculate/configs/coco_object81.json \
  --pred-dir preds/my_model/coco_object81 --limit 5 --metrics all
```

固定名单 `1 preprocess/COCO2017/val2017.txt` 按原图文件名升序保存 5,000 个 12 位 ID，已逐项核对两份 DINOde 验证集 NPY。评估和重建索引都不依赖 NPY 内的绝对路径。换模型时直接复用索引。

如需重建，在项目根目录运行 `python "1 preprocess/COCO2017/prepare.py"`，也可追加 `--config calculate/configs/coco_object81.json` 单独处理一个基准。脚本按相对于 `data_root` 的 `label_vocabulary.source` 核对类别表及顺序，从该类别表所在目录的 `masks/val` 读取 GT，调用 `build_index` 记录逐图 SHA-256。已有索引内容发生变化时需核对后显式传入 `--overwrite`。

## ADE20K_nb

`configs/ade20k_nb.json` 直接引用 `0 datasets/ADE20K/raw/ADEChallengeData2016`。框架在读取原始 GT 时忽略 0，将 1..150 映射为 0..149。模型按配置中的 150 个类别输出，整张预测图都使用有效 ID，首类为 `wall`，末类为 `flag`。保留完整文件名，例如 `preds/my_model/ade20k_nb/ADE_val_00000001.png`。

从项目根目录评估前 5 张，去掉 `--limit 5` 即可评估全集。

```bash
python calculate/eval.py --config calculate/configs/ade20k_nb.json \
  --pred-dir preds/my_model/ade20k_nb --limit 5 --metrics all
```

重建索引时运行 `python "1 preprocess/ADE20K_nb/prepare.py"`。脚本按 `sceneCategories.txt` 首列中的 `ADE_val_` ID 匹配原图和 GT，按 `objectInfo150.txt` 的 `Idx` 核对词表。每类取 `Name` 中第一个完整名称，保留多词短语。类别表中的 `Val` 统计不参与样本选择。

## Cityscapes19

`configs/cityscapes19.json` 以 `0 datasets/Cityscapes/raw` 为数据根目录。使用 [Cityscapes 的 trainId 顺序](https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py)，直接读取 `*_gtFine_labelTrainIds.png`。整张预测图使用 `0..18`，尺寸为 2048×1024（宽×高）。保留城市子目录，去掉原图的 `_leftImg8bit` 后缀，例如 `preds/my_model/cityscapes19/frankfurt/frankfurt_000000_000294.png`。

```bash
python calculate/eval.py --config calculate/configs/cityscapes19.json \
  --pred-dir preds/my_model/cityscapes19 --metrics all
```

重建索引时运行 `python "1 preprocess/cityscapes19/prepare.py"`。脚本旁的 `val.txt` 按原包 `leftImg8bit/val/` 下的城市和帧名排序，固定 frankfurt 267 帧、lindau 59 帧、munster 174 帧。

## ScanNet 类别词汇与提示词

**类别标准是 NYU40；CLIP 的提示句式没有 ScanNet 官方统一标准。**类别词表与提示模板是两项独立设置，不能为了与 VOC 一致而替换室内类别。

- `classes`：按照本地官方 TSV 的 `nyu40id / nyu40class` 保存原始 40 类名称及顺序，用于评价报告；数据源及校验值记录在 `label_vocabulary`。
- `source_label_ids`：原始 PNG ID 1–40。内部模型通道/评价 ID 为 0–39，一一对应，没有合并或删除类别；未标注 0 不生成文本类别。
- 新生成的 `per_class.csv` 同时给出内部 `id`、原始 `source_id`、原始名称 `name` 和文本短语 `text_class`，可逐项核对。
- `text_classes`：为后续模型适配提供同顺序的英文类别短语。将原表拼写 `refridgerator` 修正为 `refrigerator`，将 `otherstructure / otherfurniture / otherprop` 写为 `other structure / other furniture / other object`；这只是本项目文本别名，不改变真值语义或 ID。
- 提示句式可用 `a photo of a {class}.` 或论文原有的多模板集；前者是常见 CLIP 用法示例，不是 ScanNet 标准。当前算分代码不使用文本提示词；后续模型适配必须明确读取 `text_classes` 并记录实际模板、文本聚合方式，才算生效。[CLIP 官方模板说明](https://github.com/openai/CLIP/blob/main/data/prompts.md)

val40 模型评估需要以完整 40 类候选词汇重新推理；旧 20 类预测不能仅改标签编号就作为同协议结果。

原始 NYU40 ID 与类别（每行从左到右连续编号）：

```text
 1–10: wall, floor, cabinet, bed, chair, sofa, table, door, window, bookshelf
11–20: picture, counter, blinds, desk, shelves, curtain, dresser, pillow, mirror, floor mat
21–30: clothes, ceiling, books, refridgerator, television, paper, towel, shower curtain, box, whiteboard
31–40: person, night stand, toilet, sink, lamp, bathtub, bag, otherstructure, otherfurniture, otherprop
```

## 运行方式

在**项目根目录**执行 `conda activate datasetProcess`。`python calculate/eval.py --help` 查看参数。

```bash
# 通用模板：把配置、预测目录、范围、指标和输出目录替换成实际值。
python calculate/eval.py \
  --config calculate/configs/voc2012.json \
  --pred-dir /path/to/predictions \
  --limit 5 --metrics all \
  --output calculate/runs/my_experiment

# 实际已经可运行的命令
python calculate/eval.py \
  --config calculate/configs/voc2012.json \ 
  --pred-dir calculate/runs/sim_voc_case7_perturbation50 \
  --limit 5 --metrics all \
  --output calculate/runs/eval_all_my_experiment
```

| 选择项 | 参数 | 默认值 / 约束 |
| --- | --- | --- |
| 数据集配置 | `--config <JSON文件>` | 默认 `calculate/configs/voc2012.json`；文件内 `index` 决定固定索引，`data_root` 决定 GT 根目录 |
| 预测来源 | `--pred-dir <目录>` | 与 `--gt-as-prediction` 必须且只能选一个；后者为 GT 自评，不代表模型性能 |
| 单帧 | `--sample-id <索引中的id>` | VOC 如 `2007_000033`；ScanNet 如 `scene0568_00/000000` |
| 小批量 | `--limit N` | 固定索引前 N 帧，正整数且不超过全集；与 `--sample-id` 互斥，不是推理 batch size |
| 全量 | 不传 `--sample-id`、`--limit` | 遍历完整索引；没有 `--all` 参数 |
| 指标 | `--metrics miou\|boundary\|bf\|all` | 默认 `all`；各模式含义见下表 |
| 区域后端 | `--iou-backend official\|compare\|legacy` | 默认 `official`；仅影响 `miou/all`，边界固定使用 V2 官方后端 |
| 输出位置 | `--output <新目录>` | 默认 `calculate/runs/<数据集>_<模式>_<UTC时间>/`；指定目录必须尚不存在 |
| 尺寸恢复 | `--resize-prediction` | 默认关闭，预测与 GT 尺寸不一致时报错；开启后使用最近邻，会影响边界几何形状 |

**数据集与索引一一对应**，无需另传 `--index`；切换数据集只改 `--config` 和相应预测目录：

| 数据集 | `--config` | 配置中 `index` 指向 |
| --- | --- | --- |
| VOC2012 val，21 类 | `calculate/configs/voc2012.json` | `1 preprocess/PASCAL-VOC-2012/val_index.json` |
| VOC2012 val，20 类 | `calculate/configs/voc2012-VOC20.json` | `1 preprocess/PASCAL-VOC-2012-VOC20/val_index.json` |
| Pascal Context val，60 类 | `calculate/configs/pcontext60.json` | `1 preprocess/pcontext60/val_index.json` |
| ScanNet-25k val，40 类 | `calculate/configs/scannet25k.json` | `1 preprocess/Scannet-25k/val_index.json` |
| Pascal Context val，59 类 | `calculate/configs/pcontext59.json` | `1 preprocess/pcontext59/val_index.json` |
| COCO-Stuff val2017，171 类 | `calculate/configs/coco_stuff171.json` | `1 preprocess/COCO2017/coco_stuff171/val_index.json` |
| COCO-Object val2017，81 类 | `calculate/configs/coco_object81.json` | `1 preprocess/COCO2017/coco_object81/val_index.json` |
| ADE20K_nb，150 类 | `calculate/configs/ade20k_nb.json` | `1 preprocess/ADE20K_nb/val_index.json` |
| Cityscapes19，19 类 | `calculate/configs/cityscapes19.json` | `1 preprocess/cityscapes19/val_index.json` |

| `--metrics` | 输出指标 | 统计实现 |
| --- | --- | --- |
| `miou` | 逐类 IoU、mIoU；官方后端还输出 Acc/mAcc/aAcc | 默认 MMSegmentation；`compare` 对照旧实现，`legacy` 使用旧实现 |
| `boundary` | 逐类 BoundaryIoU、mBoundaryIoU | 现有 `boundary_iou.BoundaryIoUEvaluator`，V2 官方适配 |
| `bf` | 逐类 BF@2px/BF@5px 及其宏平均 | `metrics.Evaluator`，本项目 NumPy/SciPy 实现 |
| `all` | 上述全部指标 | `MetricEvaluator` 组合，数据只读一遍 |

```bash
# VOC 单帧：只算区域 IoU。
python calculate/eval.py --config calculate/configs/voc2012.json \
  --pred-dir /path/to/voc_predictions --sample-id 2007_000033 --metrics miou

# 已有模拟预测前 5 帧：只算 V2 Boundary IoU，默认在 runs/ 下创建新目录。
python calculate/eval.py --pred-dir calculate/runs/sim_voc_case7_perturbation50 \
  --limit 5 --metrics boundary

# 同一批预测只算 BF；改为 --metrics all 即同时算全部指标。
python calculate/eval.py --pred-dir calculate/runs/sim_voc_case7_perturbation50 \
  --limit 5 --metrics bf

# ScanNet 全量：预测目录必须覆盖完整固定名单。
python calculate/eval.py --config calculate/configs/scannet25k.json \
  --pred-dir /path/to/scannet_predictions --metrics all

# 没有模型预测时，使用 GT 检查单帧流程。
python calculate/eval.py --gt-as-prediction --sample-id 2007_000033 --metrics all
```

预测为内部连续类别编号的整数 PNG。缺少选定帧的预测会报错。含 Boundary IoU 的模式要求真实预测整张图均为有效类别。GT 自评与保留 GT ignore 的模拟目录分别使用专门的校验规则。

**路径规则：**显式传入的相对 `--config`、`--pred-dir`、`--output` 相对终端当前目录；配置内部的 `index/data_root` 相对项目根目录。索引内 GT 路径相对 `data_root`，预测路径相对 `--pred-dir`。

每次输出 `config.json`（配置/来源）、`run.log`（过程）、`metrics.json`（完整结果）、`per_class.csv`（逐类表）。分数为 0–1，无评价依据为 null；子集结果标记 `subset`，不能当作全量成绩。

依赖：基础读取/BF 见 `requirements.txt`；官方区域指标另需 `requirements-iou.txt`；V2 边界另需 `requirements-boundary.txt` 和本地 `third_party/boundary-iou-api` 源码。仅区域 legacy 或仅 BF 不需要 MMSegmentation/官方边界库。`datasetProcess` 已具备所需依赖。

## 指标口径：区域 IoU、Boundary IoU V2 与原有 BF

- **mIoU**：全数据累计混淆矩阵，逐类计算交并比，再宏平均；并集为 0 的类别为 `null`，不参与平均。不是逐图 mIoU 平均。
- **Boundary IoU**：使用 `semantic-boundary-classmask-v1` / V2，复用 `boundary_iou.BoundaryIoUEvaluator` 官方后端。每类二值掩码向内腐蚀取边界带，3×3 方形结构元，带宽 `max(1, round(0.02 × 图像对角线))` 像素；图像外视为背景。每类跨图累计边界交集/并集，再宏平均；没有取 `min(mask IoU, boundary IoU)`。边界带直接调用[论文作者实现](https://github.com/bowenc0221/boundary-iou-api/blob/master/boundary_iou/utils/boundary_utils.py)。
- **BF@2px / BF@5px**：用 1 像素内边界；按欧氏距离 ≤2/5 像素匹配同类轮廓，允许多对一邻近匹配。逐类跨图累计预测边界数、GT 边界数及各自命中数，计算 precision/recall 的 F1，再宏平均。不是语义像素 F1，也不是一对一轮廓匹配。
- **ignore 邻域**：mIoU 仅排除 GT ignore 像素；Boundary IoU 不删除 ignore 邻域，也不按 GT ignore 裁剪预测；两档 BF 共用距离 ignore 的棋盘距离大于 `max(容差)+1=6px` 的区域，避免未知区域造出轮廓或参与匹配。图像边缘仍参与评价。
- **空轮廓**：某类在全集的可评价 GT 与预测轮廓都为空时为 `null`；仅一侧为空时为 0。全 ignore 的图像不贡献区域 IoU/BF 统计；V2 Boundary IoU 中，真实预测仍可能贡献并集并得 0，GT 自评则无边界并集。
- 全部指标保存为 **0–1**，`per_class.csv` 含逐类结果。`evaluation_seconds` 是读取与算分耗时，**不是模型推理速度**。

`runs/` 每次仅生成 `config.json`、`run.log`、`metrics.json`、`per_class.csv`。配置快照记录命令、环境版本、索引/代码校验值、子集选择和预测路径；不复制图片、GT 或预测。只有完整数据集、相同配置与协议下的模型运行才能直接比较。

## 本次验证记录（2026-12-02）

| 范围 | 结果 | 保存位置 |
| --- | --- | --- |
| VOC 全量 1,449 张 GT 自评 | 四项指标均为 1.0 | `runs/voc2012_gt_selfcheck/` |
| ScanNet 旧 val20，312 个验证场景、5,436 帧 GT 自评 | 全量 mIoU=1.0 | `runs/scannet25k_gt_selfcheck_miou/` |
| ScanNet 旧 val20，索引前 5 帧 GT 自评 | 四项指标均为 1.0 | `runs/scannet25k_gt_selfcheck_boundaries5/` |
| ScanNet 当前 val40，完整 5,436 帧 GT 自评 | 全量 mIoU=1.0 | `runs/scannet25k_val40_gt_selfcheck_miou/` |
| ScanNet 当前 val40，索引前 5 帧 GT 自评 | 四项指标均为 1.0 | `runs/scannet25k_val40_gt_selfcheck_boundaries5/` |

首次实现通过 5 项人工指标自检、7 张随机标签与 MMSeg mIoU 对照、27 组边界带与作者 OpenCV 构造对照，以及单张离线 PNG 输入测试。ScanNet 全量边界指标未运行；DeCLIP/CorrCLIP 的真实模型预测尚未接入。以上自评结果均不代表模型性能。

恢复 val40 后，在 `datasetProcess` 中通过 6 项自检（新增完整 NYU40/VOC 标签映射回归）及 VOC 单张四指标回归；5,436 条样本记录、路径和 GT 校验值与旧索引逐条一致，仅词表元数据更新。当前运行依赖版本记录在各运行的 `config.json` 中。

## 调用关系与调试入口（按此顺序检查）

```text
eval.py：解析选项，选择指标
└─ miou / boundary / bf / all → 同一个 MetricEvaluator 工厂 → 共享运行流程

共享运行流程 evaluation_run.run_evaluation
  → data：配置/索引/GT/预测 → evaluator.update(pred, gt)
  → evaluator.result(classes) → JSON / CSV / 日志

MetricEvaluator 按开关组合：
  区域 IoU  → IoU_eval.IoUEvaluation → IoU_statistics.IoUEvaluator → MMSeg IoUMetric
  边界 IoU  → boundary_iou.BoundaryIoUEvaluator → label_boundary + official_boundary_iou
  BF        → metrics.Evaluator → SciPy 轮廓距离匹配
```

四种模式统一经 `MetricEvaluator` 选择评估器；`miou` 只开启 `with_region`，
`boundary` 只开启 `with_boundary`，`bf` 只开启 `with_bf`，`all` 开启全部。
`IoU_eval.evaluate()` 保留供独立区域评估入口使用，`eval.py` 不再经它分流。

| 调试顺序 | 模块 / 建议断点 | 重点检查 |
| --- | --- | --- |
| 1. 总入口 | [eval.py](eval.py)：`main/create_evaluator` | `args`、`with_region/with_boundary/with_bf`；嵌套函数与回调语法已在源码注释 |
| 2. 参数和循环 | [evaluation_run.py](evaluation_run.py)：`parse_arguments/run_evaluation` | 范围筛选后的 `rows`、逐图 `pred/gt`、最终 `result` 与保存路径 |
| 3. 数据 | [data.py](data.py)：`load_config/load_index/read_gt/map_gt_labels/read_prediction` | 索引路径、GT 校验值、评价 ID、尺寸；不读取 RGB，不运行模型 |
| 4. 指标组合 | [metrics.py](metrics.py)：`MetricEvaluator.__init__/update/result` | 所选评估器及结果合并；区域和边界计数不相互覆盖 |
| 5a. 区域 IoU | [IoU_eval.py](third_party_process/scripts/IoU_eval.py)：`IoUEvaluation`；[IoU_statistics.py](third_party_process/scripts/IoU_statistics.py)：`IoUEvaluator.update/result` | 官方分块交并计数、跨图累计、逐类 IoU 和宏平均；legacy 路径为 `metrics.Evaluator` |
| 5b. Boundary IoU | [boundary_iou.py](third_party_process/scripts/boundary_iou.py)：`BoundaryIoUEvaluator.update/update_boundaries/result` | 与独立入口相同的 V2 统计；边界带、逐类交并、均值类别范围 |
| 5c. 边界底层 | [label_boundary.py](third_party_process/scripts/label_boundary.py)：`label_to_boundary_map`；[official_boundary_iou.py](third_party_process/scripts/official_boundary_iou.py)：`compute_official_boundary_statistics` | 官方 `mask_to_boundary` 提取、官方 RLE 内核计数；保留 ignore 邻近轮廓，不裁剪预测 |
| 5d. BF | [metrics.py](metrics.py)：`Evaluator.update/result`、`boundary/safe_region` | 本项目自定义 BF：1px 轮廓、2/5px 距离匹配、跨图 precision/recall/F1；保留原 ignore 邻域规则 |

**实现约定：**总入口复用现有 V2 `BoundaryIoUEvaluator`，不调用或改动独立 [eval_boundary.py](third_party_process/scripts/eval_boundary.py) 的读图/评估/保存流程，仅复用其 `source_snapshot()`。BF 使用旧 `Evaluator`；它附带计算的旧 Boundary IoU 不作为输出，只有 V2 分数会被发布。仅 BF 模式不发布 IoU/BoundaryIoU。索引由预处理 `prepare.py` 提前生成，评估时不重建。

**核对输出：**`summary.mBoundaryIoU` / `per_class[].BoundaryIoU` 为 V2 得分；`boundary_intersection/union` 是边界计数，区别于区域 `intersection/union`。`metrics.json.boundary` 保留完整 V2 结果；各模式按需记录 `region_protocol/boundary_protocol/bf_protocol`，以及配置中的来源快照。

**回归基准：**`sim_voc_case7_perturbation50` 前 5 帧对照 `boundary_v2_prediction-evaluation_20261207T124900_475576Z`，21 类交并计数和 BoundaryIoU 严格一致，mBoundaryIoU = **0.5431130460393004**。已有报告见 [boundary_regression_check.json](runs/eval_all_boundary_v2_regression_20261208/boundary_regression_check.json)。运行 `python -B -m unittest discover -s calculate/tests -v` 检查历史基准、单项/all 一致性、未选模块不初始化及 GT 自评。

---

## 新数据集与真实 OVSS 预测接入：操作步骤（2026-12-09）⭐⭐⭐

流程：**整理数据与配置 → 生成验证索引 → 模型推理并保存预测 → 小批量检查 → 全量评估**。`eval.py` 只读取标签并算分，不运行模型；真实预测满足下面的约定后，就能替换当前模拟预测目录。

以下命令在项目根目录执行，`MyDataset`、`my_dataset`、`MyModel` 均需替换成实际名称。已有 VOC/ScanNet 配置和索引时，可直接从第 3 步接入模型。

**第 1 步：放置数据，填写配置。**

将图片、语义 GT 和验证集划分放在自定根目录（如 `/data/MyDataset`），参考 `calculate/configs/voc2012.json` 新建 `calculate/configs/my_dataset.json`。根目录内部布局需与后续 `prepare.py` 的路径拼接一致。GT 应是二维整数类别图；RGB 颜色标签、实例标注或多边形需先转换，或适配 `data.py`。

**`index` 填计划输出路径，不能留空；对应文件可以不存在，不需要创建空 JSON。** 下表区分生成索引与评估所需字段，建议一次填全：

| 字段 | 第一阶段怎么填 | 能否暂不填写？ |
| --- | --- | --- |
| `dataset` | 自定义清晰的数据集/划分/词表标识，如 `MyDataset-val3`；后续会写入索引 | 生成索引前必填 |
| `data_root` | 图片、GT、划分文件所在的实际根目录，如 `/data/MyDataset`；相对路径以项目根目录为基准 | 生成索引前必填；运行预处理时数据须已就位 |
| `index` | 计划保存索引的位置，如 `1 preprocess/MyDataset/val_index.json`；相对路径以项目根目录为基准 | 路径必填；目标文件可以尚不存在 |
| `classes` | 按内部编号 `0..C-1` 排列的评价类别名称，如 `["road", "car", "person"]`；不要把 ignore 列为类别 | 生成索引前必填，不能用空列表代替实际词表 |
| `source_label_ids` | 上述类别在原始 GT 中的编号，与 `classes` 逐项对应，如 `[7, 26, 24]`；编号不能重复 | 生成索引前必填 |
| `source_ignore_ids` | 磁盘上需要忽略的编号；与 source_label_ids 不重叠，合起来等于 allowed_source_ids | 新配置应显式提供；兼容旧配置省略该字段 |
| `ignore_index` | 内部忽略编号，当前统一填 `-1`；不能与内部类别编号 `0..C-1` 重叠 | 生成索引前必填，`load_config()` 会校验 |
| `allowed_source_ids` | 原始 GT 中所有允许出现的编号，包含评价类别以及未标注/忽略编号；不在 `source_label_ids` 中的允许编号会映射为 ignore | 仅生成索引时可省略，评估前必填；建议现在填好 |
| `protocol.version` | 当前填写 `"ovss-semantic-v1"` | 仅生成索引时可省略，评估前必填 |
| `protocol.boundary_ratio` | 沿用当前协议填 `0.02` | 仅生成索引时可省略；建议现在填好，供完整评估使用 |
| `protocol.bf_tolerances` | 沿用当前协议填 `[2, 5]`，单位为像素 | 仅生成索引时可省略；建议现在填好，供完整评估使用 |
| `text_classes` | 可选的模型文本类别短语，顺序、数量与 `classes` 一致 | 可完全省略；一旦提供，每项必须是非空字符串 |
| `label_vocabulary` | 词表来源说明，可参考 ScanNet、COCO2017 和 ADE20K_nb 配置 | 通用评估入口可省略，COCO2017 和 ADE20K_nb 的索引脚本使用其中的 `source` 和 `sha256` |

表中的“可省略”是指暂不写这个键，不是填 `""`、`null` 或空列表；代码不会自动补全评估所需字段。三个 `protocol.*` 字段要放在同一个 `"protocol": {...}` 对象中。

下面是一个**虚构三类数据集的完整配置示例**，展示填写方式。假定原始 GT 的 `7/26/24` 分别表示 road/car/person，`0/255` 表示不参与评价的像素；实际使用时必须替换为自己数据集的类别、编号和路径。

```json
{
  "dataset": "MyDataset-val3",
  "data_root": "/data/MyDataset",
  "index": "1 preprocess/MyDataset/val_index.json",
  "classes": ["road", "car", "person"],
  "source_label_ids": [7, 26, 24],
  "allowed_source_ids": [0, 7, 24, 26, 255],
  "source_ignore_ids": [0, 255],
  "ignore_index": -1,
  "protocol": {
    "version": "ovss-semantic-v1",
    "boundary_ratio": 0.02,
    "bf_tolerances": [2, 5]
  }
}
```

这个例子中，评估时 GT 的 `7 → 0`、`26 → 1`、`24 → 2`，原始 `0/255 → ignore -1`；模型预测应直接保存内部编号 `0/1/2`。配置不需要预先填写模型预测目录，它由后续运行 `eval.py` 时的 `--pred-dir` 指定。

**第 2 步：编写 `prepare.py`，生成验证索引。**

参考 `1 preprocess/PASCAL-VOC-2012/prepare.py`，新建 `1 preprocess/MyDataset/prepare.py`，按验证划分构造 `(样本ID, 图片相对路径, GT相对路径)`，调用 `data.build_index(config, pairs, split, args.overwrite)`。样本 ID 不带扩展名，跨场景同名帧用 `scene/frame` 保证唯一；图片和 GT 路径相对 `data_root`。

```bash
# 完成脚本后运行，沿用现有 prepare.py 的 --config 参数
python "1 preprocess/MyDataset/prepare.py" --config calculate/configs/my_dataset.json
```

`build_index()` 按配置中的 `index` 创建父目录并写入索引（实现见 [data.py](data.py) 的 `target.parent.mkdir(...)` 和临时文件写入/替换）。它自动保存类别信息、样本路径、`prediction=<样本ID>.png` 和 GT 校验值，此时不需要模型预测。虽然 `prepare.py` 主体只直接取用 `data_root`，公共函数仍会读取其他配置字段，不能只提供一个键。

生成的索引采用 `schema_version=1`、`split="val"`，每条样本包含 `id/image/gt/prediction/gt_sha256`；评估时会检查索引与配置的 `dataset/classes/source_label_ids` 一致。

**第 3 步：按索引推理，保存每帧预测。**

让模型读取 `data_root / row["image"]`，将结果按下表转换并导出。评估器不会自动转换模型的类别顺序或原始标签编号。

| 项目 | 必须遵守的约定 |
| --- | --- |
| 格式 | 每帧一张 `H×W` 整数类别 PNG，灰度或保留类别索引的调色板图；不能是 RGB 可视化、logits、实例编号或边界图 |
| 编号 | 像素值 `i` 对应 `classes[i]`，取值为 `0..C-1`；VOC 为 `0..20`（0=背景），ScanNet val40 为 `0..39`（0=wall），不能直接输出 NYU40 的 `1..40` |
| ignore | 使用 `--metrics all` 时，真实预测整张图均须为有效类别，包括 GT ignore 位置，不能填 -1；`--gt-as-prediction` 是独立自检模式 |
| 尺寸与位置 | 恢复到 GT 的高宽和空间位置；`--resize-prediction` 仅做最近邻缩放，不能还原裁剪位置或去除填充，且可能影响边界指标 |

**预测根目录可自定，每帧保存路径必须是 `Path(预测根目录) / row["prediction"]`。** 保留索引要求的子目录、前导零和扩展名，不加 `_pred` 后缀：

| 索引中的 `prediction` | 若预测根目录是 `/data/MyModel/predictions` |
| --- | --- |
| `000001.png` | `/data/MyModel/predictions/000001.png` |
| `scene01/000001.png` | `/data/MyModel/predictions/scene01/000001.png` |

也可将预测放在项目内，例如：

```text
calculate/runs/MyModel_my_dataset/
├── predictions/               ← --pred-dir 指向这里
│   ├── scene01/
│   │   ├── 000001.png
│   │   └── 000002.png
│   └── scene02/
│       └── 000001.png
└── evaluation/                ← --output 指向这里，由评估脚本新建
```

结构由索引决定：平铺文件名就直接放在预测根目录，不额外加场景目录。可参考 [模拟脚本](third_party_process/tests/simulate_boundary_predictions.py) 的 `prediction_output_path()` 和 `save_prediction_labels()`。评估器按固定索引取文件，不扫描目录配对；缺少选定样本会报错，多余文件不参与统计。

**第 4 步：先用前 5 张检查接入。**

确保索引前 5 条对应的预测已保存，不足 5 个样本则调小 `--limit`。省略 `--output` 时自动创建新的结果目录。

```bash
python calculate/eval.py \
  --config calculate/configs/my_dataset.json \
  --pred-dir calculate/runs/MyModel_my_dataset/predictions \
  --limit 5 --metrics all
```

**第 5 步：生成完整索引对应的预测，去掉 `--limit` 做全量评估。**

```bash
python calculate/eval.py \
  --config calculate/configs/my_dataset.json \
  --pred-dir calculate/runs/MyModel_my_dataset/predictions \
  --metrics all \
  --output calculate/runs/MyModel_my_dataset/evaluation
```

`evaluation/` 必须尚不存在，不要预先创建；重复实验换新输出目录。结果包含 `metrics.json`（完整指标）、`per_class.csv`（逐类指标）、`run.log`（日志）和 `config.json`（配置快照）。子集分数不能当作全量成绩。

**后续换模型或更新数据时：**

- 同一数据集换模型：复用配置和索引，切换 `--pred-dir`；不同数据集同时切换 `--config`。仅比较类别语义、验证名单和指标协议一致的全量结果。
- 只搬迁数据根目录：内部相对路径、文件内容和类别定义不变时，修改 `data_root` 即可复用索引。
- 改 GT、验证划分或词表：核对后重新生成索引，已有预处理入口用 `--overwrite` 显式替换；GT 校验值或词表不匹配会导致评估报错，词表变化还需同步模型输出类别顺序。
- 扩展到大词表：GT 映射输出 `int32`、ignore=-1，有效 ID 255 正常保留。大于 255 的磁盘类别编号使用 16 位 PNG 或相应的无损格式，模型导出不能强转 uint8；PNG 本身不存 -1。



## 新数据集接入流程速查（2026-12-09）

1. **放置数据：**将图片、语义 GT 和验证集划分放在自定根目录（如 `0 datasets/MyDataset/` 或 `/data/MyDataset/`），保留明确的内部目录结构。
2. **补充配置：**新建 `calculate/configs/my_dataset.json`：`dataset` 填数据集标识，`data_root` 填实际数据根目录，`index` 填计划输出路径 `1 preprocess/MyDataset/val_index.json`（文件可尚不存在）；`classes` 填有序类别名，`source_label_ids` 填逐项对应的原始 GT 编号，`allowed_source_ids` 填 GT 允许出现的全部编号，`source_ignore_ids` 明确列出磁盘忽略编号，`ignore_index` 填 `-1`；`protocol` 沿用 `version="ovss-semantic-v1"`、`boundary_ratio=0.02`、`bf_tolerances=[2,5]`。`text_classes` 等可选字段按需补充。
3. **生成验证索引：**编写 `1 preprocess/MyDataset/prepare.py`，读取配置与验证划分，按实际目录组织图片/GT 路径，调用 `data.build_index()`；它会创建索引父目录并写入 `val_index.json`，此时无需模型预测。
4. **按索引推理并保存：**让模型对索引列出的图片推理，将结果转换为与 `classes` 顺序一致的二维整数类别 PNG（`0..C-1`，与 GT 尺寸和位置对齐）。预测根目录可自定，每帧必须保存到 **`预测根目录 / 样本记录的 prediction`**；例如 `prediction="scene01/000001.png"`，就保留该子目录和文件名，不另加后缀。
5. **离线评估：**运行 `python calculate/eval.py --config calculate/configs/my_dataset.json --pred-dir /你的预测根目录 --metrics all`。先加 `--limit 5` 检查前 5 个样本，确认后覆盖完整索引并去掉该参数做全量评估；同一数据集换模型时复用配置和索引，只切换预测目录。
