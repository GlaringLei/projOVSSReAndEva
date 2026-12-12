"""从官方 Boundary IoU 到 OVSS：方块实验 → 真实标签 → 与本项目累计结果对照。

默认直接运行，读取一张 VOC GT 自评。教学分数不是模型成绩。
支持 --limit 5、--all、--config 和 --pred-dir；详见同目录 README.md。
"""
from pathlib import Path
import argparse
import sys

import numpy as np

# 准备：固定从本工作空间导入官方源码与项目代码，不依赖终端当前目录。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "third_party/boundary-iou-api"))
sys.path.insert(0, str(PROJECT_ROOT / "calculate"))
from boundary_iou.utils import mask_to_boundary
from data import load_config, load_index, project_path, read_gt, read_prediction
from metrics import Evaluator, boundary, safe_region


def learn_binary_masks():
    """第 1 步：官方函数只认识 0/1 掩码，不认识 person、wall 等类别。"""
    gt = np.zeros((64, 64), dtype=np.uint8)
    gt[20:40, 20:40] = 1
    disjoint = np.zeros_like(gt)
    disjoint[44:60, 44:60] = 1
    # np.roll 在此仅用于方块实验；方块远离图边，不会发生目标绕回另一侧。
    cases = [("完全一致", gt.copy()), ("平移 3px", np.roll(gt, 3, axis=1)),
             ("完全分离", disjoint)]
    print("[1] 人工方块：调用官方函数提取边界，自己统计交集 / 并集")
    gb = mask_to_boundary(gt, dilation_ratio=0.02).astype(bool)
    for title, pred in cases:
        pb = mask_to_boundary(pred, dilation_ratio=0.02).astype(bool)
        intersection = np.count_nonzero(pb & gb)
        union = np.count_nonzero(pb | gb)
        score = intersection / union  # 本实验所有情况都有非空边界。
        print(f"    {title}: 交集={intersection}, 并集={union}, Boundary IoU={score:.6f}")
        if title == "完全一致":
            assert score == 1.0
        elif title == "完全分离":
            assert score == 0.0
        else:
            assert 0.0 < score < 1.0


def semantic_boundary_counts(pred, gt, num_classes, ignore_index, ratio):
    """第 2 步：将一张语义标签图拆成各类掩码，返回逐类交集、并集计数。

    调用前由 Evaluator.update 检查尺寸、整数类型和有效区域内的类别编号。
    官方提供边界提取；类别拆分、ignore 处理和跨图累计属于本项目适配。
    """
    valid = gt != ignore_index
    width = max(1, int(round(ratio * np.hypot(*gt.shape))))
    # 延用当前项目协议：排除 ignore 及其 width 像素方形邻域。
    # 这不是论文自动规定的语义分割 ignore 规则；复现对照时先保持现有口径。
    support = safe_region(valid, width)
    intersections = np.zeros(num_classes, dtype=np.int64)
    unions = np.zeros(num_classes, dtype=np.int64)
    raw_unions = np.zeros(num_classes, dtype=np.int64)

    # 同时遍历 GT 和预测中的类别，以免漏算“GT 没有、预测却出现”的误检。
    for class_id in np.union1d(gt[valid], pred[valid]):
        # 同类的多个物体合并成一个类别掩码，无需实例 ID 或置信度。
        # 只在 GT 有效的位置评价；预测不能自行用 ignore 回避错误。
        g = ((gt == class_id) & valid).astype(np.uint8)
        p = ((pred == class_id) & valid).astype(np.uint8)
        gb = mask_to_boundary(g, dilation_ratio=ratio).astype(bool)
        pb = mask_to_boundary(p, dilation_ratio=ratio).astype(bool)

        # 教学对照：官方 OpenCV 腐蚀和项目 SciPy 实现应逐像素一致。
        # 在下一行打断点可检查 g、gb，再按 F11 查看两个实现。
        np.testing.assert_array_equal(gb, boundary(g.astype(bool), width))
        np.testing.assert_array_equal(pb, boundary(p.astype(bool), width))
        raw_unions[class_id] = np.count_nonzero(gb | pb)
        gb = gb & support
        pb = pb & support
        intersections[class_id] = np.count_nonzero(gb & pb)
        unions[class_id] = np.count_nonzero(gb | pb)
    return intersections, unions, raw_unions, width


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="calculate/configs/voc2012.json",
                        help="数据集配置；相对路径以项目根目录为基准")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--limit", type=int, default=1, help="固定名单的前 N 张，默认 1")
    scope.add_argument("--all", action="store_true", help="使用整个固定验证集")
    parser.add_argument("--pred-dir", help="真实预测目录；不传则使用 GT 自评")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 必须大于 0")

    learn_binary_masks()
    # 第 3 步：直接复用 data.py 的名单和 GT 映射，不转换成 COCO JSON。
    config = load_config(project_path(args.config))
    rows = load_index(config)
    if not args.all and args.limit > len(rows):
        parser.error(f"--limit 超过固定名单长度 {len(rows)}")
    rows = rows if args.all else rows[:args.limit]
    num_classes = len(config["classes"])
    ignore = config["ignore_index"]
    ratio = config["protocol"]["boundary_ratio"]
    pred_dir = project_path(args.pred_dir) if args.pred_dir else None
    print(f"[2] 数据集={config['dataset']}，样本数={len(rows)}，边界比例={ratio}")
    print("    从 --pred-dir 读取预测文件" if pred_dir else "    GT 自评：仅检查算法，不代表模型成绩")

    # 第 4 步：两条路径各自累计；最后检查官方函数适配结果与当前项目一致。
    # Evaluator 还会计算其他指标，此处仅使用其边界交并计数做对照。
    evaluator = Evaluator(num_classes, ignore_index=ignore, boundary_ratio=ratio,
                          bf_tolerances=config["protocol"]["bf_tolerances"])
    total_i = np.zeros(num_classes, dtype=np.int64)
    total_u = np.zeros(num_classes, dtype=np.int64)
    total_raw_u = np.zeros(num_classes, dtype=np.int64)
    for index, row in enumerate(rows, 1):
        gt = read_gt(config, row)
        pred = read_prediction(pred_dir, row, gt.shape) if pred_dir else gt.copy()
        evaluator.update(pred, gt)
        bi, bu, raw_bu, width = semantic_boundary_counts(pred, gt, num_classes, ignore, ratio)
        total_i += bi
        total_u += bu
        total_raw_u += raw_bu
        if index == 1 or index % 100 == 0 or index == len(rows):
            print(f"    {index}/{len(rows)}：{row['id']}，尺寸={gt.shape}，带宽={width}px")

    # 第 5 步：先把所有图片的计数相加，再除；不能先算各图得分再平均。
    np.testing.assert_array_equal(total_i, evaluator.bi)
    np.testing.assert_array_equal(total_u, evaluator.bu)
    scores = np.divide(total_i, total_u, out=np.full(num_classes, np.nan), where=total_u > 0)
    print("[3] 类别：过滤前边界并集 → 有效并集；有效交集；Boundary IoU")
    for class_id in np.flatnonzero(total_raw_u):
        name = config["classes"][class_id]
        score = f"{scores[class_id]:.6f}" if total_u[class_id] else "N/A（没有有效边界）"
        print(f"    {class_id:2d} {name:16s}: {total_raw_u[class_id]} → "
              f"{total_u[class_id]}；{total_i[class_id]}；{score}")
    present = total_u > 0
    mean = float(scores[present].mean()) if present.any() else None
    print(f"[4] mBoundaryIoU={mean}；参与均值的类别={present.sum()}/{num_classes}")
    if np.any((total_raw_u > 0) & ~present):
        print("    注意：部分有原始边界的类别被 ignore 规则全部排除，高均值不代表这些类别预测正确。")
    print("    官方边界适配路径与当前 metrics.py 的逐类累计交并计数一致。")
    print("    未出现的类别或过滤后无边界的类别不参与均值；本例只打印，不生成文件。")


if __name__ == "__main__":
    main()
