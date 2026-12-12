"""第 4 课：同一个累计器评价多张 VOC；默认前 5 张，--all 跑完整验证集。"""
import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "calculate"))
from data import load_config, load_index, read_gt, read_prediction
from metrics import Evaluator


def main():
    # 第 1 步：仅增加控制评估范围、预测来源的参数，其余流程与单张完全相同。
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--limit", type=int, default=5, help="固定名单前 N 张；默认 5 张")
    scope.add_argument("--all", action="store_true", help="完整固定验证集，不抽样")
    parser.add_argument("--pred-dir", type=Path, help="可选：真实预测 PNG 目录")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit 必须为正整数")

    # 第 2 步：小批量取前 N 条，全量使用完整列表。不要按预测文件目录重新定名单。
    config = load_config(PROJECT_ROOT / "calculate/configs/voc2012.json")
    all_rows = load_index(config)
    rows = all_rows if args.all else all_rows[:args.limit]
    print(f"[1–2] {'全量' if args.all else '子集'}：{len(rows)}/{len(all_rows)} 张")
    if args.pred_dir is None:
        print("    预测来源：把每个像素都预测为背景的教学示例，不是模型成绩。")
    else:
        print("    预测来源：", args.pred_dir)

    # 第 3 步：在循环外创建一个 Evaluator，让后续所有图片贡献到同一组计数。
    # 这是与单图最关键的区别；如果写到循环内部，每张图会清空之前的累计量。
    protocol = config["protocol"]
    evaluator = Evaluator(
        num_classes=len(config["classes"]), ignore_index=config["ignore_index"],
        boundary_ratio=protocol["boundary_ratio"], bf_tolerances=protocol["bf_tolerances"])

    # 第 4 步：每次只读一张，不要求各张图片的尺寸相同，也不用一次占用整套数据的内存。
    # 教程中的“小批量”指前几张样本依次算分，不是 GPU batch_size。
    for number, row in enumerate(rows, 1):
        try:
            gt = read_gt(config, row)
            if args.pred_dir is None:
                pred = np.zeros_like(gt)  # VOC 内部 ID=0 是背景；这是一种故意很差的预测。
            else:
                pred = read_prediction(args.pred_dir, row, gt.shape)
            evaluator.update(pred, gt)
        except Exception as exc:
            # 缺失预测、尺寸不匹配等错误不能跳过，否则评估的就不是固定范围。
            raise RuntimeError(f"样本 {row['id']} 评估失败：{exc}") from exc
        if number == 1 or number % 100 == 0 or number == len(rows):
            print(f"    已累计 {number}/{len(rows)} 张，当前 {row['id']}", flush=True)

    # 第 5 步：整个范围处理完成后再算分。内部累计的是混淆矩阵、边界交并集和命中数。
    # 不先计算每张的 mIoU 再求平均；为什么不等价，可回看第 2 课的最后一个例子。
    result = evaluator.result(config["classes"])
    print("[5] 处理张数：", result["images"], "；有效 GT 像素：", result["valid_pixels"])
    print("    范围内的总体指标：", result["summary"])
    print("    有参与像素统计的类别：")
    for class_result in result["per_class"]:
        if class_result["IoU"] is not None:
            print("   ", class_result)
    print("本教程只打印结果；需要配置快照、日志和结果文件时，使用 calculate/eval.py。")


if __name__ == "__main__":
    main()
