# 历史备份：切换官方默认计算路径前的 boundary_iou.py，下面原文件内容完整保留。
# 职责：保留旧 NumPy 交并计数和当时的评估器，供回退与独立算法对照。
# 接口：count_boundary_intersection_union(gt_boundary, pred_boundary, num_classes)
#       输入 H×W 类别边界图（-1 非边界），返回长度 C 的交集、并集计数。
#       BoundaryIoUEvaluator(class_names, ...) 默认仍为 numpy；update(pred, gt)
#       接受完整类别图，update_boundaries(pred_boundary, gt_boundary) 接受边界图；
#       result() 返回累计逐类 BoundaryIoU、mBoundaryIoU、计数等结果。
# 历史用法：from calculate.third_party_process.scripts.boundary_iou_bak import BoundaryIoUEvaluator
#           evaluator = BoundaryIoUEvaluator(["background", "target"])
#           evaluator.update(prediction, gt); result = evaluator.result()
# 新业务请导入 boundary_iou.py；只有显式 numpy/compare 模式才复用本文件的计数函数。
# 无文件读写、无模型推理、无命令行入口；依赖原有 label_boundary 和官方适配模块。
"""指标层：比较类别边界图，先累计逐类交并计数，再计算 Boundary IoU。

不读文件、不加载模型。支持直接传入 NumPy GT/预测标签，或调用
count_boundary_intersection_union() 单独比较两张已提取的边界图。
"""
import numpy as np

from .label_boundary import NON_BOUNDARY, label_to_boundary_map, validate_dense_labels
from .official_boundary_iou import compute_official_boundary_statistics

PROTOCOL_NAME = "semantic-boundary-classmask-v1"
ADAPTER_VERSION = "V2"
COMPARISON_ATOL = 1e-12


def count_boundary_intersection_union(gt_boundary, pred_boundary, num_classes):
    """输入两张 H×W 类别边界图；输出长度 C 的 int64 交集、并集数组。

    同一坐标、同一类别才是交集。两个不同类别的边界即使重合也不算命中。
    -1 表示非边界；0 是合法类别，不能通过 `图 > 0` 筛选边界。
    """
    gt = validate_dense_labels(gt_boundary, num_classes, ignore_index=NON_BOUNDARY,
                               name="GT boundary")
    pred = validate_dense_labels(pred_boundary, num_classes, ignore_index=NON_BOUNDARY,
                                 name="prediction boundary")
    if gt.shape != pred.shape:
        raise ValueError(f"边界图尺寸不一致：GT={gt.shape}, prediction={pred.shape}")
    # bincount 按类别编号计数，包含“只有预测出现”的类别，避免漏算误检。
    gt_count = np.bincount(gt[gt >= 0].astype(np.int64), minlength=num_classes)
    pred_count = np.bincount(pred[pred >= 0].astype(np.int64), minlength=num_classes)
    matched = (gt == pred) & (gt >= 0)
    intersection = np.bincount(gt[matched].astype(np.int64), minlength=num_classes)
    union = gt_count + pred_count - intersection
    return intersection.astype(np.int64), union.astype(np.int64)


class BoundaryIoUEvaluator:
    """一次评估一个实例：update(prediction, target) 多次，result() 汇总一次。

    已提取的边界图改用 update_boundaries(pred_boundary, gt_boundary)，不重复提取。
    class_names 顺序对应内部编号；mean_class_ids 可选，例如二分类仅报告
    前景均值时传 [1]。所有类别仍保留逐类结果，不因均值范围缩小而漏算。
    """
    def __init__(self, class_names, *, boundary_ratio=0.02, ignore_index=255,
                 mean_class_ids=None, iou_backend="numpy"):
        if (isinstance(class_names, str) or not len(class_names)
                or any(not isinstance(name, str) or not name.strip() for name in class_names)):
            raise ValueError("class_names 必须是非空类别名称列表")
        self.class_names = tuple(class_names)
        self.num_classes = len(self.class_names)
        validate_dense_labels(np.zeros((1, 1), dtype=np.uint8), self.num_classes,
                              ignore_index=ignore_index)
        if not np.isfinite(boundary_ratio) or boundary_ratio <= 0:
            raise ValueError("boundary_ratio 必须是有限正数")
        self.boundary_ratio = float(boundary_ratio)
        self.ignore_index = ignore_index
        ids = list(range(self.num_classes)) if mean_class_ids is None else list(mean_class_ids)
        if (not ids or any(isinstance(c, (bool, np.bool_))
                           or not isinstance(c, (int, np.integer))
                           or not 0 <= c < self.num_classes for c in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError("mean_class_ids 必须是非空、不重复的有效内部类别编号列表")
        self.mean_class_ids = [int(c) for c in ids]
        if iou_backend not in ("numpy", "official", "compare"):
            raise ValueError("iou_backend 必须为 numpy、official 或 compare")
        self.iou_backend = iou_backend
        self.intersection = np.zeros(self.num_classes, dtype=np.int64)
        self.union = np.zeros(self.num_classes, dtype=np.int64)
        # compare 独立保留官方累计量，不用 NumPy 计数冒充第二条计算路径。
        self.official_intersection = np.zeros(self.num_classes, dtype=np.int64)
        self.official_union = np.zeros(self.num_classes, dtype=np.int64)
        self.max_single_image_iou_difference = 0.0
        self.images = 0

    def update(self, prediction, target, *, gt_as_prediction=False):
        """累计一张图，返回边界图与带宽，便于断点观察或可选保存。

        prediction/target 为相同尺寸的内部类别标签，不是 logits 或 RGB。
        自评模式只允许 prediction 与 target 完全一致，此时可以保留 GT 的
        ignore；普通预测即使在 GT ignore 位置也必须给出有效类别。
        """
        gt = validate_dense_labels(target, self.num_classes, ignore_index=self.ignore_index,
                                   name="GT")
        pred = validate_dense_labels(prediction, self.num_classes,
                                     ignore_index=self.ignore_index if gt_as_prediction else None,
                                     name="prediction")
        if pred.shape != gt.shape:
            raise ValueError(f"标签尺寸不一致：GT={gt.shape}, prediction={pred.shape}")
        if gt_as_prediction and not np.array_equal(pred, gt):
            raise ValueError("GT 自评要求预测与 GT 完全相同")
        gt_boundary, width = label_to_boundary_map(
            gt, self.num_classes, self.boundary_ratio, ignore_index=self.ignore_index)
        pred_boundary, _ = label_to_boundary_map(
            pred, self.num_classes, self.boundary_ratio,
            ignore_index=self.ignore_index if gt_as_prediction else None)
        self.update_boundaries(pred_boundary, gt_boundary)
        return {"gt_boundary": gt_boundary, "pred_boundary": pred_boundary,
                "width_pixels": width}

    def update_boundaries(self, pred_boundary, gt_boundary):
        """直接累计已经提取好的边界图，返回本张图的逐类交集与并集。

        两张图均为 H×W 整数数组：-1=非边界，0..C-1=类别边界。
        不是 RGB 展示图，也不是整块类别区域；不要再次送入边界提取函数。
        调用者负责使用相同的带宽规则；数组本身无法推断提取时使用的比例。
        """
        official = None
        difference = 0.0
        if self.iou_backend in ("official", "compare"):
            official = compute_official_boundary_statistics(gt_boundary, pred_boundary, self.num_classes)
        if self.iou_backend == "official":
            intersection, union = official["intersection"], official["union"]
        else:
            intersection, union = count_boundary_intersection_union(
                gt_boundary, pred_boundary, self.num_classes)
        if self.iou_backend == "compare":
            # 先检查独立整数计数完全一致，再对照 maskUtils.iou() 返回的浮点分数。
            # 任一差异立即报错；所有检查通过之前不修改累计器。
            np.testing.assert_array_equal(intersection, official["intersection"], err_msg="官方/NumPy交集不同")
            np.testing.assert_array_equal(union, official["union"], err_msg="官方/NumPy并集不同")
            numpy_iou = np.divide(intersection, union, out=np.full(self.num_classes, np.nan), where=union > 0)
            np.testing.assert_allclose(numpy_iou, official["iou"], rtol=0, atol=COMPARISON_ATOL,
                                       equal_nan=True, err_msg="官方/NumPy单图Boundary IoU不同")
            valid = union > 0
            if valid.any():
                difference = float(np.max(np.abs(numpy_iou[valid] - official["iou"][valid])))
        # 完整校验后再更新状态，失败的样本不会留下半份计数。
        self.intersection += intersection
        self.union += union
        if self.iou_backend == "compare":
            self.official_intersection += official["intersection"]
            self.official_union += official["union"]
            self.max_single_image_iou_difference = max(self.max_single_image_iou_difference, difference)
        self.images += 1
        return {"intersection": intersection, "union": union}

    def result(self):
        """返回可直接写 JSON 的结果。分数为 0..1，无并集记 None/null。

        先跨图累计再除，不平均逐图分数；不清空状态，可用于查看中途进度。
        """
        values = [float(i / u) if u else None for i, u in zip(self.intersection, self.union)]
        supported_ids = [c for c in self.mean_class_ids if self.union[c] > 0]
        mean = float(np.mean([values[c] for c in supported_ids])) if supported_ids else None
        per_class = [dict(id=c, name=name, intersection=int(self.intersection[c]),
                          union=int(self.union[c]), BoundaryIoU=values[c],
                          included_in_mean=c in supported_ids)
                     for c, name in enumerate(self.class_names)]
        result = dict(protocol=PROTOCOL_NAME, adapter_version=ADAPTER_VERSION, images=self.images,
                    iou_backend=self.iou_backend,
                    scale="0..1; null means empty boundary union", boundary_ratio=self.boundary_ratio,
                    ignore_index=self.ignore_index, mean_class_ids=self.mean_class_ids.copy(),
                    supported_class_ids=supported_ids, evaluated_classes=len(supported_ids),
                    summary={"mBoundaryIoU": mean}, per_class=per_class)
        if self.iou_backend == "compare":
            official_values = [float(i / u) if u else None
                               for i, u in zip(self.official_intersection, self.official_union)]
            official_mean = float(np.mean([official_values[c] for c in supported_ids])) if supported_ids else None
            differences = []
            for c, item in enumerate(per_class):
                delta = abs(values[c] - official_values[c]) if values[c] is not None else None
                if delta is not None:
                    differences.append(delta)
                item.update(official_intersection=int(self.official_intersection[c]),
                            official_union=int(self.official_union[c]),
                            BoundaryIoU_official=official_values[c], abs_difference=delta)
            result["summary"].update(mBoundaryIoU_numpy=mean, mBoundaryIoU_official=official_mean)
            result["comparison"] = dict(checked_images=self.images, matched=True if self.images else None,
                                        atol=COMPARISON_ATOL,
                                        max_single_image_iou_difference=self.max_single_image_iou_difference,
                                        max_dataset_iou_difference=max(differences, default=0.0))
        return result
