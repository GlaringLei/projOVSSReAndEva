"""项目指标入口：默认复用官方 RLE 计算，跨图汇总逐类 Boundary IoU 和均值。

职责与数据流
    本模块只组织评价，不读取图片、不运行模型、不保存结果。
    完整类别图 → label_boundary 的官方边界提取 → official_boundary_iou 的
    官方 IoU/RLE 交并计数 → 按类跨图累计 → BoundaryIoU、mBoundaryIoU。
    旧 NumPy 实现已备份至 boundary_iou_bak.py，仅用于显式 numpy/compare 对照。

对外接口（注意两类接口的参数顺序）
    BoundaryIoUEvaluator(class_names, boundary_ratio=0.02, ignore_index=255,
                         mean_class_ids=None, iou_backend="official")
        class_names 按内部类别编号排序；mean_class_ids 只控制均值范围。
        official 为默认，numpy 为历史计数，compare 同时执行两路并检查一致性。
    evaluator.update(prediction, target, gt_as_prediction=False)
        输入同尺寸 H×W 完整类别图，返回 gt_boundary/pred_boundary/width_pixels。
        GT 可以有 ignore；普通预测必须全为 0..C-1，不接受 RGB、概率或 logits。
    evaluator.update_boundaries(pred_boundary, gt_boundary)
        输入已提取的类别边界图（-1 非边界、0..C-1 类别），直接累计，不重复提取。
        调用方需保证两侧采用相同带宽，返回本图 intersection/union 数组。
    evaluator.result()
        返回 JSON 可序列化字典：summary、per_class、images、协议与 backend。
        每类先累计交/并再相除，最后平均有效类别；双空为 None，不参与均值。
    count_boundary_intersection_union(gt_boundary, pred_boundary, num_classes)
        保留旧函数名，现委托官方适配器，返回两个长度 C 的 int64 数组；不累计。

用法（项目根目录中的 Python，pred/gt 已映射为内部编号）
    from calculate.third_party_process.scripts.boundary_iou import BoundaryIoUEvaluator
    evaluator = BoundaryIoUEvaluator(["background", "target"], mean_class_ids=[1])
    maps = evaluator.update(prediction=pred, target=gt)
    result = evaluator.result()  # 多张图复用同一 evaluator，多次 update 后再 result。
    # 若手中已有边界：改用 evaluator.update_boundaries(pred_boundary, gt_boundary)。

适配新模型/数据集
    在数据层完成类别映射、尺寸对齐和离散预测生成；本模块不自行缩放或 argmax。
    类别 0 是普通有效类别，不一定表示背景（ScanNet 的 0 是 wall）。
    GT ignore 不成类，不删除邻域、不裁剪预测；没有额外的 ignore 容忍区。
    本模块输出纯边界 IoU，不计算区域 IoU、实例 AP 或 min(区域IoU, 边界IoU)。
"""
import numpy as np

from .label_boundary import label_to_boundary_map, validate_dense_labels
from .official_boundary_iou import compute_official_boundary_statistics

PROTOCOL_NAME = "semantic-boundary-classmask-v1"
ADAPTER_VERSION = "V2"
COMPARISON_ATOL = 1e-12


def count_boundary_intersection_union(gt_boundary, pred_boundary, num_classes):
    """输入两张 H×W 类别边界图；输出长度 C 的 int64 交集、并集数组。

    兼容原接口名称；计算已委托官方 RLE 适配器，不再使用本地 bincount。
    同坐标同类别才算交集，-1 非边界，0 仍为有效类别；本函数不累计状态。
    """
    stats = compute_official_boundary_statistics(gt_boundary, pred_boundary, num_classes)
    return stats["intersection"], stats["union"]


class BoundaryIoUEvaluator:
    """每个模型的一次评估创建一个累计器：update() 多次，result() 汇总一次。

    已提取的边界图改用 update_boundaries(pred_boundary, gt_boundary)，不重复提取。
    class_names 顺序对应内部编号；mean_class_ids 可选，例如二分类仅报告
    前景均值时传 [1]。所有类别仍保留逐类结果，不因均值范围缩小而漏算。
    """
    def __init__(self, class_names, *, boundary_ratio=0.02, ignore_index=255,
                 mean_class_ids=None, iou_backend="official"):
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

    def update(self, prediction, target, *, gt_as_prediction=False, simulation=False):
        """累计一张图，返回边界图与带宽，便于断点观察或可选保存。

        prediction/target 为相同尺寸的内部类别标签，不是 logits 或 RGB。
        自评要求整图一致，模拟图仅允许与 GT 完全相同的 ignore 掩码。
        普通预测即使在 GT ignore 位置也必须给出有效类别。
        """
        gt = validate_dense_labels(target, self.num_classes, ignore_index=self.ignore_index,
                                   name="GT")
        pred_ignore = self.ignore_index if gt_as_prediction or simulation else None
        pred = validate_dense_labels(prediction, self.num_classes, ignore_index=pred_ignore,
                                     name="prediction")
        if pred.shape != gt.shape:
            raise ValueError(f"标签尺寸不一致：GT={gt.shape}, prediction={pred.shape}")
        if gt_as_prediction and not np.array_equal(pred, gt):
            raise ValueError("GT 自评要求预测与 GT 完全相同")
        if simulation and not np.array_equal(pred == self.ignore_index, gt == self.ignore_index):
            raise ValueError("模拟预测与 GT 的 ignore 位置不一致")
        gt_boundary, width = label_to_boundary_map(
            gt, self.num_classes, self.boundary_ratio, ignore_index=self.ignore_index)
        pred_boundary, _ = label_to_boundary_map(
            pred, self.num_classes, self.boundary_ratio,
            ignore_index=pred_ignore)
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
            # 只有显式选择历史/对照模式时才加载备份中的 NumPy 计数函数。
            from .boundary_iou_bak import count_boundary_intersection_union as count_numpy
            intersection, union = count_numpy(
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
