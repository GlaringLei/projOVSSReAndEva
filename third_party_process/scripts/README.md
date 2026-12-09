# Boundary IoU V2：使用与调试

**输入一对类别标签图，默认复用官方计算，输出逐类 Boundary IoU 和 mBoundaryIoU。** 可直接传入 NumPy 数组，也可运行离线脚本。使用 conda 环境 `datasetProcess`，沿用现有 NumPy、Pillow、OpenCV、pycocotools；不调用 MMSegmentation 或 PyTorch。

原 `boundary_iou.py` 已保存在 `boundary_iou_bak.py`，除开头新增备份说明外原内容完整保留。当前业务仍导入 `boundary_iou.py`，其默认计算已切换为官方接口。每个 Python 文件开头均有职责、接口、输入输出及使用示例，适配时可直接对照。

## 模块怎么分工

| 模块 / 核心接口 | 输入 | 输出与用途 |
| --- | --- | --- |
| `label_boundary.py`：`label_to_boundary_map()` | H×W 整数标签、类别数、比例、可选 ignore | `(boundary_map, width_pixels)`；边界图为 int32，-1=非边界、0..C-1=类别边界 |
| `boundary_iou.py`：`count_boundary_intersection_union()` | 同尺寸的 GT、预测边界图及类别数 | 兼容旧函数名，现委托官方适配器，返回交集、并集 |
| `official_boundary_iou.py`：`compute_official_boundary_statistics()` | 同尺寸的 GT、预测类别边界图及类别数 | 官方 RLE 路径的逐类交集、并集、IoU；双空类为 NaN |
| `boundary_iou.py`：`BoundaryIoUEvaluator` | 类别名称和协议；`update(prediction, target)` 输入两张内部类别图 | 累计计数；`result()` 返回逐类指标和均值；`update()` 返回本图边界图，便于调试 |
| `BoundaryIoUEvaluator.update_boundaries()` | 已提取的预测、GT 类别边界图，-1=非边界 | 直接累计并返回单张交并计数，不再次提取边界；仍用 `result()` 汇总 |
| `eval_boundary.py` | 文件路径或固定验证集索引 | 读取、映射、计算和保存结果 |
| `boundary_iou_bak.py` | 切换前的完整实现 | 回退和显式 numpy/compare 对照；不是新业务默认入口 |
| `__init__.py` | 无 | 包说明和导入示例，不执行评价 |

内部流程：`label == c` → 官方 `mask_to_boundary()` → 写回类别边界图 → 按类别累计交并计数。官方源码按本工作空间的绝对位置加载，不修改官方文件。

## 脚本之间怎么接起来

```text
你在 tests 中写的实验脚本                     eval_boundary.py（正式文件评估）
  读取 rgb、gt → 生成模拟 pred                  data.py 读取 GT 和模型预测文件
                  └───────────────────┬──────────────────┘
                                      ↓
                  boundary_iou.py：BoundaryIoUEvaluator
                  ├─ update(pred, gt)：接收完整类别图
                  │  ├─ label_boundary.py：两侧分别提取官方边界带
                  │  └─ official_boundary_iou.py：官方 IoU 和 RLE 交并计数
                  └─ result()：跨图汇总逐类 BoundaryIoU、mBoundaryIoU

boundary_iou_bak.py：历史备份，仅显式 numpy/compare 时调用旧计数。
__init__.py：包标识和使用说明，不参与计算。
```

**你写实验时只需调用 `BoundaryIoUEvaluator`，不用手动串起底层函数。** `rgb` 用来显示或送给未来的模型；指标计算只需要同尺寸的 `gt`、`pred` 类别标签。`update()` 自动提边界，不能把已经提好的边界带再传给它；已有边界带用 `update_boundaries()`。

本项目按这条顺序推进：**模拟预测跑通单帧 → 同一模拟规则跑小批量 → 换成 DeCLIP/CorrCLIP 的真实预测 → 用固定验证集比较模型。** 本目录维护实际指标实现；区域 IoU/mIoU 使用下文的 `IoU_statistics.py`，比较时固定样本、标签映射和评价协议。

## 官方 IoU 复用与双路对照

`BoundaryIoUEvaluator(..., iou_backend="compare")` 可切换计算路径：

| 值 | 计算方式 |
| --- | --- |
| `numpy` | 显式复用 `boundary_iou_bak.py` 的历史 NumPy 像素计数 |
| `official`（所有当前入口默认） | 每类边界视作一个普通二值掩码，编码 RLE，调用官方使用的 `maskUtils.iou()`；RLE 求交/并及面积供项目累计 |
| `compare` | 相同输入独立走上述两路，检查整数计数完全一致、单图 IoU 差值 ≤ 1e-12，再累计；不一致立即报错 |

**具体复用的是官方 `coco_instance_api/cocoeval.py` 中 `computeBoundaryIoU()` 使用的边界 IoU 内核 `maskUtils.iou(d_b, g_b, iscrowd)`。** 适配模块加载本地官方模块并使用其导入的 `pycocotools.mask`，`iscrowd` 固定为 0，不需要 COCO 数据集。完整 `COCOeval.computeBoundaryIoU()` 还会取 `min(区域 IoU, 边界 IoU)`；本项目输出纯 Boundary IoU，因此不调用整个实例评价流程。回归测试另行直接调用该官方方法，验证边界当作普通掩码时的数值一致性。

输入已经是边界带时直接调用 `update_boundaries()`，不再提边界。所有路径都按类别跨图累计交集/并集，然后除法并求类别均值；双空类不计入均值。RLE 是无损编码，既不改变边界带宽，也不引入额外容忍范围。

```bash
# 内存示例：8 种模拟预测，默认官方统计，显示图像，不保存文件。
python -B calculate/third_party_process/tests/debug_voc_boundary_iou.py

# 正式入口：两路对照，保存运行记录；替换为 --iou-backend official 可只用官方路径。
python calculate/third_party_process/scripts/eval_boundary.py \
  --gt-as-prediction --limit 2 --iou-backend compare
```

`compare` 结果额外包含逐类 `BoundaryIoU_official`、`abs_difference`，两路 `mBoundaryIoU` 和 `comparison` 差值报告。调试示例、评估器和正式入口默认均为 `official`；需要重做对照时显式传 `iou_backend="compare"` 或 CLI 参数。

## 1. 自己在 tests 中尝试：一帧 → 小批量

在 `calculate/third_party_process/tests/` 下自行新建 `try_boundary_iou.py`，复制以下完整示例。它复用现有 VOC 加载函数与模拟器，只打印结果，不保存中间文件。

```python
from pathlib import Path
import sys

# 文件放在上述 tests 目录时，这一行定位到项目根目录，方便直接运行或 F5 调试。
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calculate.data import load_config
from calculate.third_party_process.scripts.boundary_iou import BoundaryIoUEvaluator
from calculate.third_party_process.tests.debug_voc_boundary_masks import load_first_voc_sample
from calculate.third_party_process.tests.simulate_boundary_predictions import generate_prediction_cases

# 第 1 步：先选一帧。跑通后改成 [0, 1, 2]，就是前三帧的小批量。
sample_indices = [1]  # VOC 固定名单序号从 0 开始；这里是 2007_000042。
case_name = "random_perturbation"  # 也可改为 small_shift、target_missing 等。
config = load_config(PROJECT_ROOT / "calculate/configs/voc2012.json")

# 第 2 步：循环外创建一次累计器，同一模拟规则的多帧共用它。
evaluator = BoundaryIoUEvaluator(
    config["classes"],
    boundary_ratio=config["protocol"]["boundary_ratio"],
    ignore_index=config["ignore_index"],
    mean_class_ids=config.get("mean_class_ids"),
)  # 默认 official，不需要手动调用底层官方函数。

for index in sample_indices:
    # 第 3 步：加载 RGB 和已经映射好编号的 GT；rgb 不参与算分。
    _, row, rgb, gt = load_first_voc_sample(index=index)
    cases = generate_prediction_cases(
        gt, len(config["classes"]),
        ignore_index=config["ignore_index"], fill_class_id=0,  # VOC 背景是 0。
        perturbation_factor=6.0, smooth_sigma=12.0, random_seed=42,
    )
    pred = cases[case_name]  # H×W 的完整预测标签图，不是 RGB，也不是边界图。

    # 第 4 步：两侧自动提边界并累计；maps 可在断点中查看或交给绘图函数。
    maps = evaluator.update(prediction=pred, target=gt)
    print(row["id"], "RGB/GT/pred:", rgb.shape, gt.shape, pred.shape,
          "边界带宽:", maps["width_pixels"])

# 第 5 步：一帧得到单帧结果，多帧得到整个小批量的汇总结果。
result = evaluator.result()
print("帧数:", result["images"], "mBoundaryIoU:", result["summary"]["mBoundaryIoU"])
for item in result["per_class"]:
    if item["union"] > 0:  # 双方均无边界的类不显示，结果中仍保留为 None。
        print(item["id"], item["name"], "交集/并集:", item["intersection"], item["union"],
              "BoundaryIoU:", item["BoundaryIoU"])
```

在项目根目录运行，或在 VS Code 选择 `datasetProcess` 解释器后调试该文件：

```bash
conda activate datasetProcess
python -B calculate/third_party_process/tests/try_boundary_iou.py
```

| 你想尝试什么 | 改哪里 / 看什么 |
| --- | --- |
| 单帧评估 | `sample_indices = [1]`，最后 `images` 应为 1 |
| 小批量评估 | 改成 `[0, 1, 2]`，最后 `images` 应为 3；累计器保持在循环外 |
| 看扰动影响 | 固定样本、`smooth_sigma` 和种子，只改 `perturbation_factor`，每次重新运行 |
| 看每帧各自的分数 | 每帧另建一个累计器；循环外的累计器继续负责整批结果 |
| 查看边界图 | 断点观察 `maps["gt_boundary"]`、`maps["pred_boundary"]`，-1 为非边界 |

**小批量得分不是单帧得分的平均值。** 每类先计算 `所有帧交集之和 / 所有帧并集之和`，再对参与评价的类别求均值。不同模拟场景或不同模型各自建立累计器，不要把它们混进同一个结果。

`reference_prediction` 会将 GT ignore 填成合法预测类别，因此得分不保证为 1。若只想验证算法自评，跳过模拟预测，改用 `evaluator.update(gt, gt, gt_as_prediction=True)`；非空类别应为 1。

接入真实模型时，将生成 `cases`、选取 `pred` 的两行逻辑换成模型预测即可：先将输出转换为与 GT 同尺寸、同类别编号的 H×W 标签，后面的 `update()` / `result()` 保持不变。换成 ScanNet 时，配置和加载函数也必须一起更换：复用 `data.load_config/load_index/read_gt`，RGB 用索引路径读取；不能用 VOC 加载函数搭配 ScanNet 配置，ScanNet 的内部类别 0 是 wall，不是背景。

二分类若只报告前景，初始化时加 `mean_class_ids=[1]`；逐类结果仍包含背景。

普通预测整张图只允许有效类别 ID。只有真实执行 GT 自评时调用 `update(gt, gt, gt_as_prediction=True)`，才能保留 GT 的 ignore 编号。

若手中已经是类别边界图，使用 `evaluator.update_boundaries(pred_boundary, gt_boundary)`。调用者应保证两张图采用相同的提取带宽；不要把 RGB 展示图或完整类别区域传入。VOC 任意样本的区域预测与官方边界评估示例见 [tests/README.md](../tests/README.md#第二步从模拟区域预测跑通边界统计)。

## 2. 直接给定一张 GT 和一张预测文件

以下命令在项目根目录执行，替换两处文件路径即可：

```bash
conda activate datasetProcess
python calculate/third_party_process/scripts/eval_boundary.py \
  --config calculate/configs/voc2012.json \
  --gt /你的原始GT.png --pred /你的预测.png \
  --save-boundaries
```

GT 使用数据集的原始编号，脚本调用 `data.py` 映射；预测必须已经是内部编号。VOC：0..20；ScanNet：0..39（wall=0）。输入是单通道或调色板类别 PNG，不是 RGB 可视化、概率图或 logits。GT 与预测尺寸必须一致，不自动缩放。

单文件模式不要求验证集索引，因此也能用于其他二分类数据。最小配置示例：

```json
{
  "dataset": "binary-example",
  "classes": ["background", "target"],
  "source_label_ids": [0, 255],
  "allowed_source_ids": [0, 255],
  "ignore_index": 255,
  "protocol": {"boundary_ratio": 0.02},
  "mean_class_ids": [1]
}
```

此例原始 GT 的 255 明确映射为前景 1，预测须用 0/1；`ignore_index` 指映射后的忽略编号，不代表原始 255 必须忽略。若数据另有未标注值，应把它列入 `allowed_source_ids`，但不列入 `source_label_ids`。不能凭数值猜原始标签含义。

## 3. 使用当前固定验证集

没有真实模型预测时，可先用模拟器导出标签，再用本入口评估：

```bash
python -B calculate/third_party_process/tests/simulate_boundary_predictions.py \
  --dataset voc2012 --limit 3 --case-id 7 --output calculate/runs/sim_voc_case7
python -B calculate/third_party_process/scripts/eval_boundary.py \
  --pred-dir calculate/runs/sim_voc_case7 --limit 3
```

预测按固定索引的文件名保存，尺寸和内部编号符合本入口要求。模拟器支持单帧、前 N 帧和全量，会打印对应范围的评估命令。数据集、case ID 和全部导出参数见 [模拟器使用说明](../tests/README.md)。

```bash
# 无模型预测时先自评一张 VOC：非空类别应得 1，不代表模型成绩。
python calculate/third_party_process/scripts/eval_boundary.py \
  --gt-as-prediction --limit 1 --save-boundaries

# VOC：真实预测前 5 张。删掉 --limit 5 就评估完整固定名单。
python calculate/third_party_process/scripts/eval_boundary.py \
  --pred-dir /你的VOC预测目录 --limit 5

# ScanNet：使用同一套脚本，只换配置。
python calculate/third_party_process/scripts/eval_boundary.py \
  --config calculate/configs/scannet25k.json --gt-as-prediction --limit 2
```

| 参数 | 作用 |
| --- | --- |
| `--config` | 默认 VOC 配置；相对路径按项目根目录解析 |
| `--gt` + `--pred` | 指定一对文件，不依赖固定名单 |
| `--pred-dir` | 按索引中的 `prediction` 文件名读取，不自行扫描预测交集 |
| `--gt-as-prediction` | 替代预测来源做自评，可结合 `--gt` 或固定名单 |
| `--sample-id` / `--limit` | 单样本 / 前 N 张，二者互斥；不传则全量，无 `--all` |
| `--boundary-ratio` | 可选，覆盖配置比例，写入运行快照 |
| `--mean-class-ids 1 2 ...` | 可选，只改变均值范围，内部编号，覆盖配置同名字段 |
| `--iou-backend numpy/official/compare` | 历史 NumPy / 官方 RLE / 两路对照，默认 official |
| `--save-boundaries` | 可选，保存类别边界图为 `.npy`，默认不额外存图 |
| `--output` | 指定新的结果目录，已有目录拒绝覆盖 |

三个预测来源 `--pred`、`--pred-dir`、`--gt-as-prediction` 必须且只能选一个。所有路径参数的相对路径均以项目根目录为基准。

## 结果怎么看

默认输出到 `calculate/runs/boundary_v2_<模式>_<时间>/`：

- `config.json`：实际参数、类别映射、协议、代码哈希、官方提交、运行状态。
- `run.log`：样本编号与 ID、尺寸、实际带宽；失败时包含错误信息。
- `metrics.json`：总图数、均值、参与均值的类别及逐类计数。
- `per_class.csv`：每类 `intersection`、`union`、`BoundaryIoU`、是否参与均值和原始类别编号。
- `boundaries/000001_gt_boundary.npy` / `000001_pred_boundary.npy`：仅显式要求时保存；编号与日志对应，用 `np.load()` 读取。

分数范围 0..1。逐类分数 = 跨图片累计交集 / 累计并集；不是逐图分数平均。并集为 0 时 JSON 为 `null`、CSV 得分为空；均值只用指定范围中并集大于 0 的类别。

本入口执行 `semantic-boundary-classmask-v1`、接口版本 V2：GT ignore 不作为类别，不剔除其邻域，也不裁剪预测；ignore 上的预测边界不自动算对。全 ignore GT 对真实有效预测仍可能产生并集、得分 0；全 ignore GT 自评则无并集，得 `null`。这与旧 `calculate/metrics.py` 的邻域剔除规则不同，两者分数不能混用。

## 断点与验证

建议按顺序打断点：`read_label_pair()` 看编号映射 → `label_to_boundary_map()` 看单类掩码及官方边界 → `compute_binary_boundary_statistics()` 看官方 IoU 和 RLE 计数 → `result()` 看汇总。F11 跳过官方文件时，在 VS Code 调试配置加 `"justMyCode": false`。

对照官方计算时，在 `compute_binary_boundary_statistics()` 的 `mask_utils.iou(...)` 行增加断点，观察单类 0/1 掩码、RLE 和返回值；随后在 `update_boundaries()` 查看两路独立计数和断言。IoU 内核是编译扩展，Python 调试器可查看调用前后的数据。

在项目根目录运行回归检查：

```bash
python -m unittest discover -s calculate/third_party_process/tests -v
```

检查覆盖类别 0、图像边缘、多类别合并、ignore 邻域保留、漏检和误检、先累计再求比值、原始 0/255 二分类映射、文件与索引入口一致、错误输入和输出覆盖保护。


## 区域 IoU / mIoU（MMSegmentation）

区域指标采用 [FCN（CVPR 2015）](https://openaccess.thecvf.com/content_cvpr_2015/html/Long_Fully_Convolutional_Networks_2015_CVPR_paper.html)
使用的语义分割区域交并比口径，直接调用 [MMSegmentation IoUMetric 官方实现](https://mmsegmentation.readthedocs.io/en/main/_modules/mmseg/evaluation/metrics/iou_metric.html)。
本地已验证版本为 MMSegmentation 1.2.2、MMEngine 0.10.7、MMCV 2.1.0、PyTorch 2.7.1+cu128；使用现有 `datasetProcess` 环境，无需下载模型或 GPU。
可选依赖清单见 `calculate/requirements-iou.txt`。新环境的 PyTorch/MMCV 安装需匹配平台；运行结果始终记录实际版本和官方源码 SHA-256。

| 文件 | 职责 |
| --- | --- |
| `IoU_statistics.py` | `IoUEvaluator`：只接收同尺寸内部标签数组，调用官方计数与指标换算，不读取数据集 |
| `IoU_eval.py` | 区域指标评估模块：`IoUEvaluation` 包装统计后端；`evaluate(args)` 供总调度调用；也能独立运行 |
| `../tests/IoU_test.py` | 人工案例、ScanNet 映射、已有五张 VOC 预测与完整官方展示接口的回归测试 |
| `calculate/metrics.py` | `MetricEvaluator` 组合指标；保留 `Evaluator` 作为独立历史实现及对照 |
| `calculate/eval.py` | 总调度：区域任务调用 `IoU_eval.evaluate()`；多指标任务组合评估器后共享一次读取 |
| `calculate/evaluation_run.py` | 通用运行设施：参数解析、调用 `data.py` 读取、日志和保存；通过注入评估器复用，不依赖总入口 |

调用方向：`eval.py → IoU_eval.evaluate() → IoUEvaluation → IoU_statistics.IoUEvaluator`。
独立运行 `IoU_eval.py` 时，`main() → evaluate()`，不导入或调用 `eval.py`。
`IoU_eval` 与总入口共用 `evaluation_run.py → data.py` 的读取及结果保存设施；
多指标模式为 `eval.py → metrics.MetricEvaluator → IoU_eval.IoUEvaluation → IoU_statistics`，只读一遍标签。
旧 `metrics.Evaluator` 仅作为 legacy 后端、compare 对照及现有边界/BF 实现，不会回调总入口。
区域统计不依赖 Boundary IoU 模块；切换 VOC/ScanNet 只需换配置，模型只需提供符合索引的预测 PNG。
当前 `eval.py --metrics all` 的区域指标已切换为官方；其中边界和 BF 仍使用原 v1 协议。
已有 Boundary IoU V2 独立入口及协议不变，不能将两个边界协议的结果混用。

### 口径与精度

- 官方 `intersect_and_union()` 返回每类交集 I、并集 U、预测数量 P、GT 数量 G；先跨图累加，再通过官方 `total_area_to_metrics()` 换算。
- `IoU = I/U`；`mIoU` 是可评价类别 IoU 的宏平均，不是逐图平均。VOC 包含背景；ScanNet 沿用完整 NYU40 映射。
- 同时输出每类 `Acc = I/G`、`mAcc` 和整体像素准确率 `aAcc`。GT 缺席但预测出现的类 IoU 为 0、Acc 为空；双空类 IoU 为空。全 ignore 的样本贡献 0 个有效像素。
- 仅 GT 的 ignore 像素被排除；有效 GT 上的非法预测（包括 255）直接报错。读取和标签映射复用 `data.py`，默认不缩放。
- 官方 `histc` 使用 float32；本适配器每块最多 2**20 像素，使用官方函数逐块计数后以 float64 累计，保持大数据集的整数计数精度。分块对区域指标等价，不适用于边界提取。
- JSON/CSV 保存未舍入的 0–1 数值，空值为 null/空单元格。官方 `compute_metrics()` 的展示值是百分比保留两位小数，因此不能直接与 JSON 做数值相等比较。测试另行验证完整官方 `process()/compute_metrics()` 的展示结果。
- `--iou-backend official` 默认以官方结果为准；`compare` 额外独立运行原 `metrics.Evaluator`，逐图和累计计数要求完全一致，IoU/mIoU 绝对误差 ≤1e-12；失败直接报错。`legacy` 显式使用旧实现，无 MMSeg 依赖。

### 运行与测试

```bash
conda activate datasetProcess
# 已有 5 张模拟预测：官方与历史实现对照
python calculate/third_party_process/scripts/IoU_eval.py \
  --pred-dir calculate/runs/sim_voc_case7_perturbation50 --limit 5 \
  --iou-backend compare

# 核心入口等价调用；去掉 --limit 即评价完整固定索引
python calculate/eval.py --metrics miou --iou-backend compare \
  --pred-dir calculate/runs/sim_voc_case7_perturbation50 --limit 5

# ScanNet 完整词表自评（只验证流程，不是模型性能）
python calculate/third_party_process/scripts/IoU_eval.py \
  --config calculate/configs/scannet25k.json --gt-as-prediction --limit 1

# 区域指标回归，包括已有五张预测；不修改输入、不生成新的预测
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover \
  -s calculate/third_party_process/tests -p IoU_test.py -v
```

所有输出写入新目录，拒绝覆盖。`config.json` 保存配置、样本 ID、预测/索引/代码哈希、官方版本与源码哈希；
`metrics.json` 保存汇总与对照（官方纯区域模式以 O(C) 计数替代完整混淆矩阵；legacy/all 模式保留矩阵）；`per_class.csv` 保存计数、逐类分数和误差；`run.log` 保存运行过程。
计时是读取与统计耗时，compare 模式还包含对照计算，不能视为模型推理性能。

### 2026-12-08 五张模拟预测对照

结果目录：`calculate/runs/iou_voc_case7_compare5/`。
样本依次为 2007_000033、2007_000042、2007_000061、2007_000123、2007_000129。
目录名虽包含 perturbation50，原 `simulation.json` 实际记录 perturbation_factor=30.0；本次直接读取已有预测，未重新生成。

| 类别 | 官方 IoU | 历史 IoU | 绝对差 |
| --- | ---: | ---: | ---: |
| background | 0.942496194547493 | 0.942496194547493 | 0 |
| aeroplane | 0.838066502846123 | 0.838066502846123 | 0 |
| bicycle | 0.769432802458787 | 0.769432802458787 | 0 |
| boat | 0.747410143230340 | 0.747410143230340 | 0 |
| person | 0.821071310793197 | 0.821071310793197 | 0 |
| train | 0.943295743047765 | 0.943295743047765 | 0 |

其余 15 类双空，不参与均值。两路逐图和累计 I/U/P/G 计数完全一致；mIoU 均为 **0.8436287828206175**，
mAcc=0.8772408653239023，aAcc=0.9583632882375865。完整官方展示接口 mIoU=84.36%。
这是 5 张模拟预测的子集评估，不是 VOC 全量或真实 OVSS 模型成绩。
