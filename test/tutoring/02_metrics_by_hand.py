"""第 2 课：用能手算的标签，理解 mIoU、Boundary IoU 和 BF。无需参数。"""
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "calculate"))
from metrics import Evaluator


def main():
    # 第 1 步：造一对 2×2 的标签。0=背景，1=目标；不需要原图或模型。
    # 两个位置预测正确，两个位置预测错误，方便逐像素手算。
    gt = np.array([[0, 0], [1, 1]], dtype=np.uint8)
    pred = np.array([[0, 1], [0, 1]], dtype=np.uint8)
    print("[1] GT：\n", gt, "\n预测：\n", pred)

    # 第 2 步：创建累计器 → 交入一对标签 → 读取结果。这是最重要的三个调用。
    # 小数组先只看 mIoU。with_boundary=False 不计算边界指标。
    evaluator = Evaluator(num_classes=2, with_boundary=False)
    evaluator.update(pred, gt)  # 参数顺序：预测在前，真值在后。
    result = evaluator.result(["background", "object"])
    print("[2] 混淆矩阵（行=GT，列=预测）：\n", evaluator.confusion)

    # 第 3 步：用混淆矩阵手算。每类 TP=1、FP=1、FN=1，IoU=1/(1+1+1)。
    # 类别 0 和类别 1 的 IoU 都是 1/3，所以二者平均 mIoU 也是 1/3。
    tp = np.diag(evaluator.confusion)
    fp = evaluator.confusion.sum(axis=0) - tp
    fn = evaluator.confusion.sum(axis=1) - tp
    manual_iou = tp / (tp + fp + fn)
    print("[3] TP：", tp, "；FP：", fp, "；FN：", fn)
    print("    手算逐类 IoU：", manual_iou, "；程序 mIoU：", result["summary"]["mIoU"])
    assert np.isclose(result["summary"]["mIoU"], 1 / 3)

    # 第 4 步：看“边界容差”是什么意思。40×40 图中放一条竖线，预测右移 3px。
    # 没有使用 np.roll，避免边缘绕回；两条线各有 15 个像素，位于图像内部。
    gt = np.zeros((40, 40), dtype=np.uint8)
    pred = np.zeros_like(gt)
    gt[10:25, 10] = 1
    pred[10:25, 13] = 1
    evaluator = Evaluator(num_classes=2)  # 换一组实验，必须创建新的累计器。
    evaluator.update(pred, gt)
    result = evaluator.result(["background", "object"])
    object_result = result["per_class"][1]

    # 当前带宽 round(0.02 × 对角线) 为 1px；细线本身就是自己的内边界。
    # 两条线不重叠，目标类 Boundary IoU=交集/并集=0/30=0。
    # 以下只看目标类；总体均值还包括背景，不能把二者混为一谈。
    print("[4] 目标类的边界带交集/并集：", evaluator.bi[1], "/", evaluator.bu[1])
    print("    目标类结果：", object_result)
    for tolerance in (2, 5):
        # bf 的四项计数分别是：预测轮廓数、GT轮廓数、命中预测数、命中GT数。
        npred, ngt, matched_pred, matched_gt = evaluator.bf[tolerance][1]
        precision = matched_pred / npred
        recall = matched_gt / ngt
        score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(f"    BF@{tolerance}px：P={matched_pred}/{npred}，"
              f"R={matched_gt}/{ngt}，F1={score}")
    assert object_result["BoundaryIoU"] == 0
    assert object_result["BF@2px"] == 0  # 相距 3px，2px 内找不到对应轮廓。
    assert object_result["BF@5px"] == 1  # 相距 3px，5px 内能全部匹配。

    # 第 5 步：为什么多图不能直接平均各图 mIoU？看一张小图与一张大图。
    # 第一张：1 个背景像素预测正确，单图 mIoU=1。
    # 第二张：9 个目标像素全部错分成背景，单图 mIoU=0。
    # 全集：背景 IoU=1/10，目标 IoU=0，宏平均=0.05，而不是 (1+0)/2=0.5。
    evaluator = Evaluator(num_classes=2, with_boundary=False)
    evaluator.update(np.array([[0]]), np.array([[0]]))
    evaluator.update(np.zeros((3, 3), dtype=int), np.ones((3, 3), dtype=int))
    result = evaluator.result(["background", "object"])
    print("[5] 跨图累计的混淆矩阵：\n", evaluator.confusion)
    print("    正确的全集 mIoU：", result["summary"]["mIoU"], "；逐图平均则错误地得到 0.5")
    assert np.isclose(result["summary"]["mIoU"], 0.05)


if __name__ == "__main__":
    main()
