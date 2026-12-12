# 第 2–4 课：从单张到全量，调用 metrics.py 算分

本项目文件名是 `metrics.py`，表示“评价指标”；混淆矩阵 matrix 是它内部使用的一种统计表。

先理解三个文件的分工：**data.py 提供标签数组，metrics.py 根据标签算分，eval.py 负责选择样本、调用前两者并保存结果。**本组教程直接调用项目的 `Evaluator`，不依赖 MMSegmentation，也不需要模型权重。

## 每个指标具体计算什么

所有输入都是同样大小的二维整数数组：`pred` 是预测类别，`gt` 是真值类别。每次调用的参数顺序是 `update(pred, gt)`。RGB 图片只用于观察，不直接参与算分。

| 指标 | 通俗含义 | 项目计算方式 |
| --- | --- | --- |
| 每类 IoU | 这一类“预测区域”和“真值区域”重合了多少 | `TP / (TP + FP + FN)` |
| mIoU | 各类别区域分割表现的平均值 | 对各类 IoU 做宏平均，跳过并集为 0 的类 |
| 每类 Boundary IoU | 预测和真值的边缘带重合了多少 | 同类边界带的交集像素数 / 并集像素数 |
| BF@2px、BF@5px | 预测轮廓与真值轮廓是否足够接近 | 在 2px/5px 容差内统计匹配，计算 precision、recall，再求 F1 |

对某一类而言：**TP** 是正确预测为该类的像素；**FP** 是其他类被误判为该类的像素；**FN** 是该类被漏判为其他类的像素。

BF 的计算要分两个方向：

```text
P = 在容差内找到同类 GT 轮廓的预测轮廓像素数 / 全部预测轮廓像素数
R = 在容差内找到同类预测轮廓的 GT 轮廓像素数 / 全部 GT 轮廓像素数
F1 = 2 × P × R / (P + R)
```

这里是欧氏距离邻近匹配，允许多对一；不是所有区域像素的普通分类 F1。BF@2 比 BF@5 对定位更严格。

边界带向类别区域内部提取，宽度为 `max(1, round(0.02 × 原图对角线))`；BF 则取 1px 内轮廓。项目排除 GT ignore；Boundary IoU 另排除 ignore 的带宽邻域，BF 两档共用排除 ignore 的 6px 方形邻域。所有边界距离都在原始 GT 像素坐标下计算，完整定义见 [calculate/README.md](../../calculate/README.md#指标口径ovss-semantic-v1)。

多张图时先按类别累计全部计数，再算各类指标并宏平均。结果中的 `mBoundaryIoU`、`mBF@2px`、`mBF@5px` 都是类别平均；`per_class` 保存单类结果。没有可评价支持的类为 `None`（保存 JSON 后为 `null`），不是 0；实际目标被完全漏掉时，该类区域 IoU 为 0，边界指标还取决于是否存在可评价的轮廓。

## 第 2 课：先用手算验证理解

运行 [02_metrics_by_hand.py](02_metrics_by_hand.py)：

```bash
conda activate datasetProcess
cd /home/lei/projects/projOVSSReAndEva
python test/tutoring/02_metrics_by_hand.py
```

脚本从上到下有三个小实验：

1. **2×2 标签**：打印混淆矩阵及 TP/FP/FN，每类 IoU 都是 `1/3`，mIoU 也是 `1/3`。
2. **轮廓偏移 3px**：只看目标类，Boundary IoU 为 `0`、BF@2 为 `0`、BF@5 为 `1`。总体均值还包括背景，所以不要把目标类分数当作整体分数。
3. **两张不同大小的图**：第一张 1 个像素正确、第二张 9 个像素错误。全量累计后的 mIoU 为 `0.05`，直接平均两个单图 mIoU 却会得到 `0.5`。

建议在 `evaluator.update(pred, gt)` 上打断点，按 F11 看内部累计过程；执行完后查看 `evaluator.confusion`、`evaluator.bi`、`evaluator.bu` 和 `evaluator.bf`。`result()` 用这些计数计算分数，不会清空累计器。

## 第 3 课：评价一张真实 VOC 标签

运行 [03_metrics_one_voc.py](03_metrics_one_voc.py)：

```bash
python test/tutoring/03_metrics_one_voc.py
```

步骤：读取首张 GT → 构造预测 → 创建累计器 → `update` 一次 → `result` 看结果。脚本分别演示：

- 预测完全等于 GT：有评价支持的各项指标为 1。
- 把左半图的前景漏成背景：观察区域和边界分数如何变化。

这两种预测均由 GT 人工构造，只用于教学，不能登记为模型成绩。`gt.copy()` 保证改预测时不改真值；每组预测单独创建 `Evaluator`，避免混在一起累计。

首图的一个实际现象：正确预测时，飞机的 IoU=1，但边界指标为 `None`。原因是 VOC 标注在物体轮廓附近存在 ignore 区域，当前协议再排除其邻域后，飞机没有剩余的可评价边界；总体边界均值此时只来自背景。这不代表飞机边界已被验证为完美。第 2 课使用没有 ignore 的细线，便于单独理解边界公式。比较结果时应同时查看逐类支持情况。

核心用法如下，实际脚本会从配置读取类别和协议：

```python
evaluator = Evaluator(num_classes=21, ignore_index=255)
evaluator.update(pred, gt)                 # 单张只调用一次
result = evaluator.result(config["classes"])
print(result["summary"])                 # 总体宏平均
print(result["per_class"][1])             # 内部 ID=1，即 VOC 飞机类别
```

不要将 RGB 图片或 logits 直接传给 `update`；输入应是每像素一个类别 ID 的数组。GT 为 ignore 的位置不计分，有效 GT 上的非法预测 ID 会报错。

## 第 4 课：小批量与全量，只改变样本范围

运行 [04_metrics_many_voc.py](04_metrics_many_voc.py)：

```bash
# 默认前 5 张：用“全预测为背景”演示一个很差的预测结果。
python test/tutoring/04_metrics_many_voc.py

# 只处理 1 张，或前 10 张。
python test/tutoring/04_metrics_many_voc.py --limit 1
python test/tutoring/04_metrics_many_voc.py --limit 10

# 完整 VOC 验证集 1449 张，四项指标都计算。
python test/tutoring/04_metrics_many_voc.py --all

# 已有真实预测时，传目录替换教学预测；文件名须与索引一致。
python test/tutoring/04_metrics_many_voc.py --limit 5 --pred-dir /path/to/voc_predictions
python test/tutoring/04_metrics_many_voc.py --all --pred-dir /path/to/voc_predictions
```

`--limit` 和 `--all` 互斥。所谓小批量是“固定名单前几张依次算分”，不是把图片堆成一个 GPU batch；每张图可以有不同尺寸，但各自的预测和 GT 必须同尺寸。

关键结构是：

```python
evaluator = Evaluator(...)                # 循环外创建一次
for row in selected_rows:
    gt = read_gt(config, row)
    pred = ...                           # 教学预测，或从磁盘读取真实预测
    evaluator.update(pred, gt)            # 每张更新同一个累计器
result = evaluator.result(config["classes"])  # 全部完成后取结果
```

不要把初始化放到循环里；那样每次都会丢掉前面图片的计数。不要直接平均每张的 mIoU；每次实验、每个模型应使用新的累计器。

建议在循环内 `evaluator.update(pred, gt)` 上设置条件断点 `number == 2`，观察第二张处理前后的混淆矩阵；结束后 `result["images"]` 应等于选定范围的图片数。范围变大后出现的类别可能更多，因此不同子集的分数不能当作同条件的模型对比。

## 从教程过渡到 eval.py

以上脚本只打印结果，不保存实验记录。正式评估需要保存命令、配置、指标和日志时，使用统一入口：

```bash
# 同样的真实预测目录，分别评价单张、前5张、全量。
python calculate/eval.py --pred-dir /path/to/voc_predictions --sample-id 2007_000033
python calculate/eval.py --pred-dir /path/to/voc_predictions --limit 5
python calculate/eval.py --pred-dir /path/to/voc_predictions
```

注意：**第 4 课用 `--all` 表示全量，eval.py 则省略样本筛选参数表示全量。**后者不接受 `--all`。没有真实预测时可改用 `--gt-as-prediction` 校验流程，输出会标记为 GT 自评。

## 已运行的示例检查

在 `datasetProcess` 下已运行手算案例、VOC 单张、前 5 张及全量 1,449 张示例。全量“全预测背景”的教学 mIoU 为 `0.03491334348`（约 3.4913%），它不是模型成绩。还将前 5 张教学预测写成临时 PNG，确认第 4 课与 `eval.py` 对同一组输入算出的四项指标完全一致。
