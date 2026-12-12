"""标签与边界转换层：将完整类别区域转换为官方算法的内部边界带。

职责
    检查内部标签 → 按类生成临时 0/1 区域掩码 → 调用本地官方
    mask_to_boundary() → 合并为一张保留类别编号的 H×W 边界图。
    不读数据集、不计算 IoU、不输出文件、不生成预测；每次只处理一个类别掩码。

对外接口
    validate_dense_labels(labels, num_classes, ignore_index=None, name="labels")
        输入非空二维整数/布尔标签，检查类别范围，返回数组而不修改数据。
        允许编号 0..C-1；需要接受 GT ignore 时必须显式传入 ignore_index。
    label_to_boundary_map(labels, num_classes, ratio=0.02, ignore_index=None)
        输入完整类别图，输出 (boundary_map, width_pixels)。
        boundary_map 为 int32：-1=非边界，0..C-1=类别边界带。
        width_pixels = max(1, round(ratio * 图像对角线))，与官方算法一致。
    get_official_boundary_function()
        加载并缓存工作空间官方 mask_to_boundary；只对需要单类调试的调用方开放。
        返回函数接收 uint8 的 0/1 完整区域和 dilation_ratio，输出 0/1 边界带。

用法（gt 是已读取并映射的完整类别图）
    from calculate.third_party_process.scripts.label_boundary import label_to_boundary_map
    gt_boundary, width = label_to_boundary_map(gt, num_classes=21, ignore_index=255)
    pred_boundary, _ = label_to_boundary_map(pred, num_classes=21)
    # 交给 BoundaryIoUEvaluator.update_boundaries(pred_boundary, gt_boundary) 统计。
    # 更常用的 BoundaryIoUEvaluator.update(pred, gt) 会自动完成以上步骤。

适配约定
    数据集原始编号先经 data.py 映射；模型 logits/RGB 先由模型适配层转为类别 ID。
    输入是整个类别区域，不能将一像素轮廓或已提取边界再次输入，否则会重复提取。
    GT ignore 不成类，但邻近的已知类别边界保留；它不是额外的边界容忍区。
    类别 0 正常保留（是否是背景由数据集定义）。调用方统一两侧尺寸和 ratio。
    依赖 NumPy 及本地官方源码使用的 OpenCV/pycocotools，无命令行入口。
"""
from functools import lru_cache
import importlib.util
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_SOURCE = (PROJECT_ROOT / "third_party/boundary-iou-api/boundary_iou"
                   / "utils/boundary_utils.py")
NON_BOUNDARY = -1


@lru_cache(maxsize=1)
def get_official_boundary_function():
    """加载本工作空间的官方函数，避免误用环境中另一个版本的同名包。

    只加载一次；这里不复制或修改算法。依赖官方代码使用的 OpenCV 和
    pycocotools。缺少依赖时 Python 会直接报告对应包名。
    """
    if not OFFICIAL_SOURCE.is_file():
        raise FileNotFoundError(f"找不到官方边界源码：{OFFICIAL_SOURCE}")
    spec = importlib.util.spec_from_file_location("ovss_official_boundary_utils", OFFICIAL_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.mask_to_boundary


def validate_dense_labels(labels, num_classes, *, ignore_index=None, name="labels"):
    """检查二维整数标签和编号范围；返回数组视图，不修改原始标签。

    GT 可显式允许 ignore_index；真实预测不传该参数，从而在整张图上
    拒绝 ignore、负数或越界类别。不能让预测通过标记 ignore 回避误检。
    """
    if (isinstance(num_classes, (bool, np.bool_))
            or not isinstance(num_classes, (int, np.integer))
            or not 1 <= num_classes <= np.iinfo(np.int32).max):
        raise ValueError("num_classes 必须是正整数，且类别编号能用 int32 表示")
    if ignore_index is not None:
        if (isinstance(ignore_index, (bool, np.bool_))
                or not isinstance(ignore_index, (int, np.integer))
                or 0 <= ignore_index < num_classes):
            raise ValueError("ignore_index 必须是类别范围之外的整数")
    labels = np.asarray(labels)
    if labels.ndim != 2 or not labels.size or labels.dtype.kind not in "uib":
        raise ValueError(f"{name} 必须是非空 H×W 整数类别图，实际为 {labels.shape}/{labels.dtype}")
    allowed = (labels >= 0) & (labels < num_classes)
    if ignore_index is not None:
        allowed |= labels == ignore_index
    if not allowed.all():
        unknown = np.unique(labels[~allowed]).tolist()
        raise ValueError(f"{name} 含非法类别编号 {unknown}；类别范围为 0..{num_classes - 1}")
    return labels


def label_to_boundary_map(labels, num_classes, ratio=0.02, *, ignore_index=None):
    """返回 (类别边界图, 带宽像素数)，默认比例为图像对角线的 2%。

    labels：H×W 类别图；num_classes：类别数；ignore_index：允许但不提取的编号。
    每次只构造一个临时 0/1 掩码，不生成 C 张文件或 C×H×W 常驻数组。
    ignore 不属于任何类别，但不删除相邻轮廓，也不增加额外容忍区。
    """
    labels = validate_dense_labels(labels, num_classes, ignore_index=ignore_index)
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("ratio 必须是有限正数")
    height, width = labels.shape
    # 与官方函数使用完全相同的取整方式，便于保存实际带宽并调试。
    # 用于返回给调试界面、日志，告诉你这张图用了多少像素的带宽。
    width_pixels = max(1, int(round(ratio * np.sqrt(height ** 2 + width ** 2))))
    boundary_map = np.full(labels.shape, NON_BOUNDARY, dtype=np.int32)
    mask_to_boundary = get_official_boundary_function()
    for class_id in np.unique(labels):
        if ignore_index is not None and class_id == ignore_index:
            continue
        class_mask = (labels == class_id).astype(np.uint8)
        # 实际传给 官方函数 的是 ratio，不是 width_pixels。
        boundary_band = mask_to_boundary(class_mask, dilation_ratio=ratio).astype(bool)
        # 官方边界带位于原类别内部；不同类别互斥，所以写回时不会冲突。
        boundary_map[boundary_band] = int(class_id)
    return boundary_map, width_pixels
