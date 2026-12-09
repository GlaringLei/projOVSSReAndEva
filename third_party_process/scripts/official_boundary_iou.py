"""官方 IoU 适配层：已提取边界 → RLE 编码 → 官方 IoU 与交并像素数。

职责与官方来源
    复用 boundary-iou-api/boundary_iou/coco_instance_api/cocoeval.py 中
    computeBoundaryIoU() 使用的 maskUtils.iou(d_b, g_b, iscrowd)。
    实际加载该模块导入的 pycocotools.mask；输入每个类别的一对边界带，固定
    iscrowd=0，计算普通交并比。不调用完整 COCOeval 的 min(区域IoU, 边界IoU)、
    实例匹配或 AP，不需要 COCO 数据集，也不修改官方源码。

对外接口
    compute_binary_boundary_statistics(gt_mask, pred_mask)
        输入同尺寸 H×W 的 0/1 整数或 bool 边界带，只处理一个类别。
        输出字典：intersection/union 为整数像素数，iou 为 0..1 的浮点数。
    compute_official_boundary_statistics(gt_boundary, pred_boundary, num_classes)
        输入两张 H×W 类别边界图（-1 非边界、0..C-1 有效类）。
        输出字典：intersection/union 是长度 C 的 int64 数组，iou 是浮点数组。
        GT 未出现而预测出现的类别仍计算；不同类别不会相互匹配。
    get_official_coco_module()
        首次加载后缓存本地官方模块，便于源码溯源与调试；一般业务无需直接调用。

用法（gt_boundary、pred_boundary 已由 label_boundary 提取）
    from calculate.third_party_process.scripts.official_boundary_iou import (
        compute_official_boundary_statistics, compute_binary_boundary_statistics)
    stats = compute_official_boundary_statistics(gt_boundary, pred_boundary, num_classes=21)
    airplane = compute_binary_boundary_statistics(gt_boundary == 1, pred_boundary == 1)
    # stats["iou"][1] 是该图飞机类得分；统计全数据集应交给 BoundaryIoUEvaluator。

结果约定与模块边界
    RLE 是无损编码；IoU 来自官方内核，交并计数另由 RLE merge/area 独立取得。
    单侧为空得 0；双侧为空将官方原始 0 转为 NaN，表示无支持、应排除类别均值。
    NaN 是底层内存约定；BoundaryIoUEvaluator.result() 转为可写 JSON 的 None。
    不再次提边界、不改变带宽、不处理 GT 原始 ignore 编号、不累计跨图状态。
    跨图需要累计交并像素后求比值，不能简单平均此处逐图 iou。
    依赖 NumPy、pycocotools 和工作空间官方源码；无命令行入口、无文件产物。
"""
from functools import lru_cache
import importlib.util

import numpy as np

from .label_boundary import NON_BOUNDARY, PROJECT_ROOT, validate_dense_labels

OFFICIAL_IOU_SOURCE = (PROJECT_ROOT / "third_party/boundary-iou-api/boundary_iou"
                       / "coco_instance_api/cocoeval.py")


@lru_cache(maxsize=1)
def get_official_coco_module():
    """加载当前工作空间的官方模块，复用其中的 maskUtils，保留源码可追溯性。

    不创建 COCO 数据集，不读 JSON，不运行 COCOeval 构造器或多进程预处理。
    官方 maskUtils 就是 pycocotools.mask，其 IoU 内核在编译扩展中执行。
    """
    if not OFFICIAL_IOU_SOURCE.is_file():
        raise FileNotFoundError(f"找不到官方 IoU 源码：{OFFICIAL_IOU_SOURCE}")
    spec = importlib.util.spec_from_file_location("ovss_official_cocoeval", OFFICIAL_IOU_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_binary_boundary_statistics(gt_mask, pred_mask):
    """一对 H×W 的 0/1 边界带 → 官方 IoU 及独立 RLE 交集、并集计数。

    RLE 是无损掩码编码，不会变更边界像素。iscrowd=[0] 表示普通掩码，
    使 IoU 的分母是两侧并集；使用 crowd 会改变分母，不适合本项目。
    """
    gt, pred = np.asarray(gt_mask), np.asarray(pred_mask)
    if gt.shape != pred.shape or gt.ndim != 2 or not gt.size:
        raise ValueError("GT/预测边界掩码必须为非空、同尺寸的 H×W 数组")
    for name, mask in (("GT", gt), ("prediction", pred)):
        if mask.dtype.kind not in "uib" or not np.all((mask == 0) | (mask == 1)):
            raise ValueError(f"{name} 必须是 0/1 二值边界掩码，不是类别图或 RGB")
    mask_utils = get_official_coco_module().maskUtils
    # 与官方使用的 pycocotools 编码格式一致：uint8、按列连续的 Fortran 布局。
    gt_rle = mask_utils.encode(np.asfortranarray(gt, dtype=np.uint8))
    pred_rle = mask_utils.encode(np.asfortranarray(pred, dtype=np.uint8))
    official_iou = float(mask_utils.iou([pred_rle], [gt_rle], [0])[0, 0])

    # 独立通过 RLE 求交、并和面积，不借用 NumPy 路径的像素计数。
    # 不能用逐图 IoU 简单平均，也不通过 IoU 的浮点数反推整数交集。
    intersection = int(mask_utils.area(mask_utils.merge([gt_rle, pred_rle], intersect=True)))
    union = int(mask_utils.area(mask_utils.merge([gt_rle, pred_rle], intersect=False)))
    # pycocotools 的双空 IoU 为 0。本项目双空表示无支持，应排除类别均值。
    score = official_iou if union else float("nan")
    return {"intersection": intersection, "union": union, "iou": score}


def compute_official_boundary_statistics(gt_boundary, pred_boundary, num_classes):
    """类别边界图 → 三个长度 C 的数组：intersection、union、iou。

    每个类别的全部边界像素视作一个掩码；不拆连通域，不做跨类别匹配。
    非边界为 -1，背景类别 0 正常参与；双方均无边界的类别 IoU 为 NaN。
    """
    gt = validate_dense_labels(gt_boundary, num_classes, ignore_index=NON_BOUNDARY,
                               name="GT boundary")
    pred = validate_dense_labels(pred_boundary, num_classes, ignore_index=NON_BOUNDARY,
                                 name="prediction boundary")
    if gt.shape != pred.shape:
        raise ValueError(f"边界图尺寸不一致：GT={gt.shape}, prediction={pred.shape}")
    intersection = np.zeros(num_classes, dtype=np.int64)
    union = np.zeros(num_classes, dtype=np.int64)
    scores = np.full(num_classes, np.nan)
    # 使用两侧出现类别的并集，保证 GT 没有但预测出现的误检类也会进入计算。
    for class_id in np.union1d(np.unique(gt), np.unique(pred)):
        if class_id == NON_BOUNDARY:
            continue
        stats = compute_binary_boundary_statistics(gt == class_id, pred == class_id)
        intersection[class_id] = stats["intersection"]
        union[class_id] = stats["union"]
        scores[class_id] = stats["iou"]
    return {"intersection": intersection, "union": union, "iou": scores}
