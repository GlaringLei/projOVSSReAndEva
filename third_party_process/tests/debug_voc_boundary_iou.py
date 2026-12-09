"""第二步调试：GT/模拟预测均为完整类别图，由评估器提取边界、算分并显示。

直接运行，无需参数；终端打印交并计数和得分，Matplotlib 显示边界与柱状图。
全程使用内存数组。生成器不提边界，绘图不算分，不保存中间文件。
"""
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from calculate.third_party_process.scripts.boundary_iou import BoundaryIoUEvaluator
from calculate.third_party_process.tests.debug_voc_boundary_masks import (
    load_first_voc_sample, verify_boundary_masks)
from calculate.third_party_process.tests.simulate_boundary_predictions import (
    create_prediction_figure, generate_prediction_cases, select_simulation_classes)


def evaluate_prediction_cases(gt_labels, cases, config, *, iou_backend="official"):
    """接收完整类别图，返回 (results, boundary_maps)，两个字典都以场景名索引。

    results 保存项目指标；boundary_maps 保存评估器实际使用的 GT/预测边界及带宽，
    供展示使用，避免另做一套提取。这里只组织评估，不生成预测、不画图。
    默认 official：复用官方 RLE 计算；显式传 compare 才逐类打印与历史 NumPy 的差异。
    这些场景是同一个样本的不同模拟模型，不能混进同一个累计器求平均。
    真正评估同一个模型的多张图时，才复用一个实例多次 update()。
    """
    results = {}
    boundary_maps = {}
    for name, prediction_labels in cases.items():
        evaluator = BoundaryIoUEvaluator(
            config["classes"], boundary_ratio=config["protocol"]["boundary_ratio"],
            ignore_index=config["ignore_index"], mean_class_ids=config.get("mean_class_ids"),
            iou_backend=iou_backend)
        # 推荐断点：输入是完整区域编号。两侧逐类转 0/1 掩码、调用官方提取，
        # 再 update_boundaries() 计数；此处不把已提取的边界图当作类别标签。
        boundary_maps[name] = evaluator.update(prediction_labels, gt_labels)
        result = evaluator.result()
        results[name] = result
        mean = result["summary"]["mBoundaryIoU"]
        mean_text = "N/A" if mean is None else f"{mean:.6f}"
        print(f"\n[{name}] mBoundaryIoU={mean_text}，"
              f"参与均值的类别={result['evaluated_classes']}")
        print("    ID  类别          交集      并集    BoundaryIoU"
              + ("  OfficialIoU  |差值|" if iou_backend == "compare" else ""))
        for item in result["per_class"]:
            if item["union"] > 0:
                line = (f"    {item['id']:2d}  {item['name']:12s} {item['intersection']:7d} "
                        f"{item['union']:9d}    {item['BoundaryIoU']:.6f}")
                if iou_backend == "compare":
                    line += f"    {item['BoundaryIoU_official']:.6f}  {item['abs_difference']:.2e}"
                print(line)
        if iou_backend == "compare":
            print(f"    官方均值={result['summary']['mBoundaryIoU_official']}；"
                  f"最大单图类别差值={result['comparison']['max_single_image_iou_difference']:.2e}；"
                  "交集/并集整数计数一致")
    return results, boundary_maps


def create_score_figure(results, class_names):
    """并排显示逐类得分与均值；不存在的类使用 NaN 留空，不画成 0 分。"""
    import matplotlib.pyplot as plt

    names = list(results)
    class_ids = sorted({item["id"] for result in results.values()
                        for item in result["per_class"] if item["union"] > 0})
    x = np.arange(len(names))
    bar_width = 0.8 / (len(class_ids) + 1)
    figure, axis = plt.subplots(figsize=(13, 5))
    for offset, c in enumerate(class_ids):
        values = [results[name]["per_class"][c]["BoundaryIoU"] for name in names]
        values = [np.nan if v is None else v for v in values]
        positions = x - 0.4 + bar_width * (offset + 0.5)
        axis.bar(positions, values, bar_width,
                 label=class_names[c])
        # N/A 和 0 都没有柱高，额外标字区分“不参与评价”与“参与但完全错误”。
        for position, value in zip(positions, values):
            if np.isnan(value) or value == 0:
                axis.text(position, 0.015, "N/A" if np.isnan(value) else "0",
                          ha="center", va="bottom", fontsize=7, rotation=90)
    means = [results[name]["summary"]["mBoundaryIoU"] for name in names]
    means = [np.nan if v is None else v for v in means]
    axis.bar(x - 0.4 + bar_width * (len(class_ids) + 0.5), means, bar_width,
             label="mBoundaryIoU", color="0.25")
    if all("mBoundaryIoU_official" in result["summary"] for result in results.values()):
        official = [results[name]["summary"]["mBoundaryIoU_official"] for name in names]
        official = [np.nan if value is None else value for value in official]
        axis.plot(x - 0.4 + bar_width * (len(class_ids) + 0.5), official, "r_",
                  markersize=10, label="official mBoundaryIoU")
    axis.set_xticks(x, [name.replace("_", "\n") for name in names])
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("Boundary IoU (0..1)")
    axis.set_title("Per-class scores and mean | absent class = N/A (no bar)")
    axis.legend(ncol=len(class_ids) + 1)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    return figure


def main():
    # 第 1 步：复用上一个示例的读取函数，获取同一张 GT，不从显示图像反推标签。
    config, row, _, gt = load_first_voc_sample(index=0)
    print(f"\n样本={row['id']}；以下均为模拟预测区域，不是模型成绩。")
    target_id, wrong_id = select_simulation_classes(
        gt, len(config["classes"]), ignore_index=config["ignore_index"], fill_class_id=0)
    if target_id is None:
        print("当前帧无非填充目标（仅背景或全 ignore），目标漏检和错类场景保持参考预测。")
    else:
        print(f"自动目标={target_id}:{config['classes'][target_id]}，"
              f"错类={wrong_id}:{config['classes'][wrong_id]}")

    # 第 2 步：改变下列参数，可观察平移、缺失和随机波动的影响。
    # perturbation_factor 单位为像素；固定 smooth_sigma 和 random_seed 后比较不同幅度。
    perturbation_factor, smooth_sigma, random_seed = 30.0, 12.0, 42
    cases = generate_prediction_cases(gt, len(config["classes"]),
                                      target_class_id=target_id, wrong_class_id=wrong_id,
                                      small_shift=3, large_shift=12, missing_fraction=0.5,
                                      perturbation_factor=perturbation_factor,
                                      smooth_sigma=smooth_sigma, random_seed=random_seed,
                                      ignore_index=config["ignore_index"], fill_class_id=0)
    print(f"random_perturbation：最大位移{perturbation_factor}px，"
          f"平滑尺度{smooth_sigma}px，随机种子{random_seed}。")
    # 第 3 步：评估器统一从区域提边界。下面画的就是它实际计分所用的数组。
    results, boundary_maps = evaluate_prediction_cases(gt, cases, config)
    first_maps = next(iter(boundary_maps.values()))
    gt_boundary = first_maps["gt_boundary"]
    print(f"\n实际评价边界带宽={first_maps['width_pixels']}px")
    verify_boundary_masks(gt, gt_boundary, config)  # 独立核对，不替换评估器输出。
    prediction_boundaries = {name: maps["pred_boundary"] for name, maps in boundary_maps.items()}
    print("\n未出现且无预测边界的类别为 N/A，不参与均值；wrong_class 将目标区域改为所选错类。")
    print("reference_prediction 已将 GT ignore 填为背景，其边界得分不保证为1。")
    print("漏检改变完整区域，背景边界也重新提取；all_fill_class 是整图预测背景，仍有图像外沿边界。")
    # 第 4 步：使用 Matplotlib 的当前后端显示，不强制指定桌面后端，不保存图片。
    import matplotlib.pyplot as plt
    create_prediction_figure(gt, cases, config["classes"], row["id"], results=results,
                             map_kind="labels", ignore_index=config["ignore_index"])
    create_prediction_figure(gt_boundary, prediction_boundaries, config["classes"], row["id"],
                             results=results, map_kind="boundaries")
    create_score_figure(results, config["classes"])
    plt.show()


if __name__ == "__main__":
    main()
