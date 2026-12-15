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
        ignore_index=config["ignore_index"], background_id=0,  # VOC21 背景是 0。
        perturbation_factor=6.0, smooth_sigma=12.0, random_seed=42,
    )
    pred = cases[case_name]  # H×W 的完整预测标签图，不是 RGB，也不是边界图。

    # 第 4 步：两侧自动提边界并累计；maps 可在断点中查看或交给绘图函数。
    maps = evaluator.update(prediction=pred, target=gt, simulation=True)
    print(row["id"], "RGB/GT/pred:", rgb.shape, gt.shape, pred.shape,
          "边界带宽:", maps["width_pixels"])

# 第 5 步：一帧得到单帧结果，多帧得到整个小批量的汇总结果。
result = evaluator.result()
print("帧数:", result["images"], "mBoundaryIoU:", result["summary"]["mBoundaryIoU"])
for item in result["per_class"]:
    if item["union"] > 0:  # 双方均无边界的类不显示，结果中仍保留为 None。
        print(item["id"], item["name"], "交集/并集:", item["intersection"], item["union"],
              "BoundaryIoU:", item["BoundaryIoU"])
