"""读取 VOC 指定样本，并排显示类别区域、GT 一像素内轮廓和评价边界带。

直接运行，无需参数。只读取数据、打印检查结果和显示图像；不保存图片、
边界数组、日志或指标。本例不需要预测图，也不计算 Boundary IoU。
"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from calculate.data import load_config, load_index, project_path, read_gt
from calculate.third_party_process.scripts.label_boundary import (
    NON_BOUNDARY, get_official_boundary_function, label_to_boundary_map, validate_dense_labels)


def load_first_voc_sample(index=0):
    """复用 data.py 读取固定名单中 index 对应的样本，序号从 0 开始。

    保留原函数名兼容已有示例；默认 0 保留当前选择的 2007_000033。
    修改此默认值即可同步切换两个模拟入口；也可显式传 index=1、2 等。
    """
    config = load_config(PROJECT_ROOT / "calculate/configs/voc2012.json")
    rows = load_index(config)
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(rows):
        raise ValueError(f"index 必须是 0..{len(rows) - 1} 的整数")
    row = rows[index]  # 沿用固定验证集顺序，不按文件名重新排序。
    gt = read_gt(config, row)   # 核对 GT 哈希并映射编号；不会把标签转成 RGB。
    image_path = project_path(config["data_root"]) / row["image"]
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"))
    if rgb.shape[:2] != gt.shape:
        raise ValueError(f"原图与 GT 尺寸不一致：{rgb.shape[:2]} / {gt.shape}")
    return config, row, rgb, gt


def extract_gt_contour_map(gt, num_classes, ignore_index=255):
    """从 GT 类别标签直接提取一像素内轮廓，仅用于观察真实标签的区域边缘。

    定义：一个已标注像素的 8 邻域中只要有不同编号，它就是本类的轮廓像素。
    图像外视为非类别；ignore 不生成轮廓，但与 ignore 接壤的已知类别轮廓保留。
    输出仍为 int32：-1=非轮廓，0..C-1=对应类别的轮廓，背景 0 不丢失。
    这是由标签推导的离散轮廓，不是数据集中另有一份边界 GT；不用于替代评价带。
    """
    gt = validate_dense_labels(gt, num_classes, ignore_index=ignore_index, name="GT")
    height, width = gt.shape
    # 先转为有符号类型，保证图像外的 -1 不会溢出成 uint8 的 255。
    padded = np.pad(gt.astype(np.int32), 1, mode="constant", constant_values=NON_BOUNDARY)
    same_neighbors = np.ones(gt.shape, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbor = padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
            same_neighbors &= neighbor == gt
    is_contour = (gt != ignore_index) & ~same_neighbors
    contour_map = np.full(gt.shape, NON_BOUNDARY, dtype=np.int32)
    contour_map[is_contour] = gt[is_contour]
    return contour_map


def verify_boundary_masks(gt, boundary_map, config, contour_map=None):
    """检查合成边界图与官方单类输出逐像素一致，并打印各类区域/边界像素数。

    此检查验证的是提取与合成过程，不涉及模型预测，也不新增 ignore 处理。
    返回 GT 中实际出现的有效类别，供后面的图逐行显示。
    """
    ignore = config["ignore_index"]
    ratio = config["protocol"]["boundary_ratio"]
    class_ids = [int(c) for c in np.unique(gt) if c != ignore]
    assert boundary_map.shape == gt.shape
    assert boundary_map.dtype == np.int32
    assert np.all(boundary_map[gt == ignore] == NON_BOUNDARY), "ignore 不能成为类别边界"
    assert set(np.unique(boundary_map)).issubset({NON_BOUNDARY, *class_ids})
    official_boundary = get_official_boundary_function()
    if contour_map is None:
        contour_map = extract_gt_contour_map(gt, len(config["classes"]), ignore)
    # 该比例仅用于验证“一层腐蚀”的等价性，不改动实际评价比例。
    one_pixel_ratio = 1.0 / np.sqrt(gt.shape[0] ** 2 + gt.shape[1] ** 2)

    # 检查配置中的所有类别，包含本图没有出现的类别，防止合成时凭空多出边界。
    for class_id, name in enumerate(config["classes"]):
        class_mask = (gt == class_id).astype(np.uint8)
        boundary_mask = boundary_map == class_id  # 必须用 ==，背景 0 也要保留。
        expected = official_boundary(class_mask, dilation_ratio=ratio).astype(bool)
        np.testing.assert_array_equal(boundary_mask, expected)
        contour_mask = contour_map == class_id
        expected_contour = official_boundary(class_mask, dilation_ratio=one_pixel_ratio).astype(bool)
        np.testing.assert_array_equal(contour_mask, expected_contour)
        assert np.all(~contour_mask | boundary_mask), "一像素内轮廓应包含在实际评价边界带中"
        assert not np.any(boundary_mask & (gt != class_id)), "内部边界带不能超出本类区域"
        if class_id in class_ids:
            assert boundary_mask.any(), f"非空类别 {name} 不应丢失全部边界"
            print(f"  {class_id:2d} {name:12s}：区域 {int(class_mask.sum()):6d} 像素，"
                  f"1px轮廓 {int(contour_mask.sum()):5d} 像素，"
                  f"评价边界带 {int(boundary_mask.sum()):6d} 像素；逐像素对照通过")
    return class_ids


def create_debug_figure(rgb, gt, boundary_map, config, sample_id, width_pixels, class_ids,
                        contour_map=None):
    """在内存中画总览和逐类 mask；返回 Figure，不显示、不保存，方便单独调试。

    第一行：RGB / GT 类别图 / GT 一像素内轮廓 / 实际评价边界带。
    之后每类一行：完整区域 / 一像素轮廓 / 评价边界带 / 两种边界叠加 RGB。
    黑白 mask 中白色为 1；彩色总览用相同颜色表示同一个类别。
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if contour_map is None:
        contour_map = extract_gt_contour_map(gt, len(config["classes"]), config["ignore_index"])

    # 为本图出现的类别分配易分辨的颜色，背景也用亮色，避免与非边界黑色混淆。
    palette = np.array([[0.0, 0.75, 1.0], [1.0, 0.35, 0.05], [0.3, 0.85, 0.25],
                        [0.8, 0.25, 0.9], [1.0, 0.85, 0.0]])
    colors = {class_id: palette[i % len(palette)] for i, class_id in enumerate(class_ids)}
    gt_colors = np.full((*gt.shape, 3), 0.55)  # 未赋类别颜色的位置，即 ignore，显示灰色。
    boundary_colors = np.zeros((*gt.shape, 3))  # 非边界 -1 显示黑色。
    contour_colors = np.zeros((*gt.shape, 3))
    for class_id in class_ids:
        gt_colors[gt == class_id] = colors[class_id]
        boundary_colors[boundary_map == class_id] = colors[class_id]
        contour_colors[contour_map == class_id] = colors[class_id]

    figure, axes = plt.subplots(len(class_ids) + 1, 4, figsize=(17, 3.3 * (len(class_ids) + 1)),
                                squeeze=False, sharex=True, sharey=True)
    axes[0, 0].imshow(rgb, interpolation="nearest")
    axes[0, 0].set_title("RGB image")
    axes[0, 1].imshow(gt_colors, interpolation="nearest")
    axes[0, 1].set_title("GT labels (gray = ignore)")
    axes[0, 2].imshow(contour_colors, interpolation="nearest")
    axes[0, 2].set_title("GT-derived inner contour (1px)")
    axes[0, 3].imshow(boundary_colors, interpolation="nearest")
    axes[0, 3].set_title(f"Boundary IoU evaluation band ({width_pixels}px)")

    for row_index, class_id in enumerate(class_ids, start=1):
        name = config["classes"][class_id]
        class_mask = gt == class_id
        contour_mask = contour_map == class_id
        boundary_mask = boundary_map == class_id
        axes[row_index, 0].imshow(class_mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[row_index, 0].set_title(f"{class_id}: {name} | region ({class_mask.sum()} px)")
        axes[row_index, 1].imshow(contour_mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[row_index, 1].set_title(f"1px contour ({contour_mask.sum()} pixels)")
        axes[row_index, 2].imshow(boundary_mask, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        axes[row_index, 2].set_title(f"{width_pixels}px evaluation band ({boundary_mask.sum()} pixels)")
        # 只在边界像素处混合颜色，避免用整幅半透明 mask 把原图压暗。
        overlay = rgb.astype(np.float64) / 255.0
        overlay[boundary_mask] = 0.35 * overlay[boundary_mask] + 0.65 * colors[class_id]
        overlay[contour_mask] = [1.0, 1.0, 0.0]  # 黄色为 1px 轮廓，色带为实际评价区域。
        axes[row_index, 3].imshow(overlay, interpolation="nearest")
        axes[row_index, 3].set_title(f"{name} | band + yellow contour")

    for axis in axes.flat:
        axis.set_axis_off()
    legend = [Patch(facecolor=colors[c], label=f"{c}: {config['classes'][c]}") for c in class_ids]
    legend += [Patch(facecolor="0.55", label=f"ignore: {config['ignore_index']} (GT)"),
               Patch(facecolor="black", label="non-boundary: -1"),
               Patch(facecolor="yellow", label="1px contour (RGB overlays)")]
    figure.legend(handles=legend, loc="lower center", ncol=min(5, len(legend)), fontsize=9)
    figure.suptitle(f"VOC {sample_id} | GT region vs. 1px contour vs. {width_pixels}px evaluation band",
                   fontsize=14)
    figure.tight_layout(rect=(0, 0.055, 1, 0.95))
    return figure


def main():
    # 第 1 步：在下一行打断点，F11 进入 data.py；看 RGB 和 GT 的区别。
    config, row, rgb, gt = load_first_voc_sample()
    original_gt = gt.copy()
    print(f"VOC 固定验证集当前样本：{row['id']}，GT 尺寸={gt.shape}")
    print(f"GT 编号={np.unique(gt).tolist()}，ignore 像素={np.count_nonzero(gt == config['ignore_index'])}")

    # 第 2 步：从同一张 GT 分别提取细轮廓（显示）和配置带宽的边界带（评价）。
    # 两者都来自完整类别区域，不把 contour_map 再送进官方边界提取函数。
    contour_map = extract_gt_contour_map(gt, len(config["classes"]), config["ignore_index"])
    boundary_map, width_pixels = label_to_boundary_map(
        gt, len(config["classes"]), config["protocol"]["boundary_ratio"],
        ignore_index=config["ignore_index"])
    np.testing.assert_array_equal(gt, original_gt)  # 检查提取过程没有改写 GT。
    print(f"边界图编号={np.unique(boundary_map).tolist()}，内部边界带宽={width_pixels}px")

    # 第 3 步：验证每类 mask 与官方结果一致，且轮廓没有因 ignore 邻域被删掉。
    class_ids = verify_boundary_masks(gt, boundary_map, config, contour_map)
    print("检查通过。并排显示完整区域、1px内轮廓和实际评价边界带，不保存文件。")

    # 第 4 步：普通 WSL 桌面会话使用 Tk 弹窗；VS Code/Jupyter 的交互后端沿用原配置。
    # 若环境自动选中了只渲染、不弹窗的 Agg，尝试改为 TkAgg，避免运行后静默无图。
    import matplotlib
    try:
        if matplotlib.get_backend().lower() == "agg":
            matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        create_debug_figure(rgb, gt, boundary_map, config, row["id"], width_pixels, class_ids,
                            contour_map)
    except ImportError as error:
        raise RuntimeError("数据和边界检查已通过，但当前会话无法启用绘图窗口。"
                           "请在可访问 WSLg 桌面的 VS Code/WSL 终端运行，并确认 Tk 可用。"
                           "本脚本不会改为保存图片。") from error
    plt.show(block=True)


if __name__ == "__main__":
    main()
