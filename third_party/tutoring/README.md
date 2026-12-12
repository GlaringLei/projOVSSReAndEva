# Boundary IoU 迁移小课

先运行 [01_boundary_iou_to_ovss.py](01_boundary_iou_to_ovss.py)：**人工方块 → 真实 VOC 标签 → 官方函数与项目指标对照**。默认只读取一张 GT，不需要模型预测或 COCO 数据集。

## 官方 tools 的五个入口有什么区别

这些入口按“数据集格式 + 任务协议”划分，不是五种新的 Boundary IoU 公式。下表结果均指开启 `--iou-type boundary` 时；脚本默认模式是 `segm`。

| 官方脚本 | 任务与输入 | 输出重点 | 默认带宽比例 |
| --- | --- | --- | --- |
| `coco_instance_evaluation.py` | COCO 实例标注 JSON、预测实例 JSON（掩码、类别、置信度） | Boundary AP / AR | 0.02 |
| `lvis_instance_evaluation.py` | LVIS 实例 JSON；遵循 LVIS 标注与评价规则 | Boundary AP，包含类别频次等分组 | 0.02 |
| `cityscapes_instance_evaluation.py` | Cityscapes 实例 ID 真值图、预测掩码及描述文件 | Cityscapes 实例 Boundary AP | 0.005 |
| `coco_panoptic_evaluation.py` | 全景分割片段 ID 图 + 描述各片段类别的 JSON | Boundary PQ，以及 SQ、RQ | 0.02 |
| `cityscapes_panoptic_evaluation.py` | Cityscapes 全景标注图与 JSON | Boundary PQ，以及 SQ、RQ | 0.005 |

实例分割区分“第一个人、第二个人”；全景分割还覆盖道路、天空等区域。OVSS 当前只问“这个像素是什么类别”，同类物体不需要实例编号。

LVIS 入口还支持特定的 COCO/COCOfiedLVIS 用法，并提供 `--max-dets`（默认 300）；这不意味着它能直接读取任意语义标签。COCO 实例 Boundary 模式采用 `min(Mask IoU, Boundary IoU)` 参与实例匹配；本教程计算的是类别边界交并比，不套用 AP 匹配。

本地来源：[官方说明](../boundary-iou-api/README.md)、[五个入口](../boundary-iou-api/tools)、[核心边界函数](../boundary-iou-api/boundary_iou/utils/boundary_utils.py)。

## 本项目应该改哪个入口

**本项目的入口继续使用 `calculate/eval.py`。** 可参考官方 `coco_instance_evaluation.py` 的“读参数 → 读输入 → 累计 → 汇总”顺序，但其 COCO 数据读取和实例匹配不适用于当前任务。

要复用的算法位于 `boundary_iou/utils/boundary_utils.py`：

```python
from boundary_iou.utils import mask_to_boundary
```

```text
data.py：读取固定名单、GT、预测，统一内部类别编号
    ↓
每类生成 0/1 掩码：label == class_id
    ↓
官方 mask_to_boundary：把目标向内腐蚀，原区域减去内部得到边界带
    ↓
项目适配：处理 ignore，累计每类边界交集与并集
    ↓
每类 Boundary IoU = 累计交集 / 累计并集
mBoundaryIoU = 对有有效并集的类别取平均
```

当前 `calculate/metrics.py` 已经有边界实现，本课先做对照，正式评估代码保持现状。对照通过说明指定输入和协议下实现一致，不代表实例 AP 或论文模型成绩已复现。

## 按顺序运行

在 WSL 中激活已经装好官方依赖的环境。教程优先导入本工作空间克隆的源码，使用 NumPy、OpenCV、pycocotools，以及项目现有的 Pillow、SciPy；不调用 PyTorch 或 MMSegmentation。

```bash
conda activate datasetProcess
cd /home/lei/projects/projOVSSReAndEva

# 1. 无参数：方块实验 + 第一张 VOC GT 自评。
python third_party/tutoring/01_boundary_iou_to_ovss.py

# 2. 固定名单前 5 张：观察跨图累计。
python third_party/tutoring/01_boundary_iou_to_ovss.py --limit 5

# 3. 换成 ScanNet：读取时由 data.py 完成 NYU40 编号映射。
python third_party/tutoring/01_boundary_iou_to_ovss.py \
  --config calculate/configs/scannet25k.json --limit 2
```

已有模型预测后运行（把路径替换为你的实际预测目录）：

```bash
python third_party/tutoring/01_boundary_iou_to_ovss.py \
  --pred-dir /你的VOC预测目录 --limit 5
```

预测必须按索引中的 `prediction` 路径保存为单通道类别 PNG，尺寸与 GT 一致。VOC 使用内部 ID 0..20；ScanNet 使用 0..39，内部 0 是 wall，不能把原始 NYU40 的 1..40 直接作为预测输入。教程不自动缩放预测。

| 参数 | 含义 |
| --- | --- |
| `--config` | 默认 VOC；可换成 ScanNet 配置 |
| `--limit N` | 固定名单前 N 张，默认 1 |
| `--all` | 整个固定验证集，与 `--limit` 互斥 |
| `--pred-dir` | 模型预测目录；省略时用 GT 自评 |

配置和预测目录的相对路径均相对于项目根目录。脚本只打印结果；正式实验归档继续用 `calculate/eval.py`。`--all` 会执行两条实现的对照，比正式单路评估慢。

## 看懂输出与断点

1. `learn_binary_masks()`：看 `gt`、`gb`、`pb`。完全一致得 1，分离得 0，平移得到中间值。
2. `semantic_boundary_counts()`：看 `g`、`p` 如何把类别图变成二值掩码；在 `mask_to_boundary()` 上按 F11 进入官方源码。
3. 看 `support`、`raw_unions` 和 `unions`：理解 ignore 过滤移除了哪些边界。
4. 回到 `main()`：看 `total_i`、`total_u` 在循环外初始化、循环内累计、循环后求比值。数组逐项断言验证与 `Evaluator` 一致。

无参数即可用 VS Code 的“调试当前 Python 文件”，解释器选择 `datasetProcess`。若 F11 跳过第三方源码，可在调试配置中设置 `"justMyCode": false`。

## 迁移时必须明确的规则

- 官方函数输入为 `uint8` 的 0/1 掩码；不能直接输入含多个类别编号的整张 GT。
- 带宽按原图对角线计算，至少 1px；本课读取项目配置的 0.02，不沿用 Cityscapes 的 0.005。
- ignore 仅由 GT 决定。本课延用当前项目“排除 ignore 及带宽邻域”的协议，这部分是本项目规则，不是官方基础函数自带的语义评估协议。
- 已验证 VOC 第一张图（`2007_000033`）的飞机边界被上述规则全部排除，显示 `N/A`。GT 自评和全背景预测的边界均值均为 1，仅背景贡献统计；这不能证明飞机边界预测正确。后续正式冻结协议前需要单独审查 ignore 规则，本课不擅自修改它。
- 某类累计并集为 0 时不参与均值；只在 GT 或预测一侧出现的有效边界会产生并集，得分为 0。
- 当前 VOC 配置为含背景 21 类，ScanNet 为 NYU40；不在教程里暗中改成 VOC20。
- 开放词汇影响模型如何识别类别；进入指标层后，仍是对齐后的类别 ID 图。无需把同类区域拆成实例，也不计算 AP/PQ。
