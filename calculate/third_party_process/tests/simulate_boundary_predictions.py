"""从完整 GT 类别标签生成可控的区域预测；可独立运行，用 Matplotlib 查看。

输入 GT 为 H×W 类别编号（可含 ignore），输出各场景的 H×W 完整预测标签。
本模块只生成预测和展示，不提取评价边界、不算分。
不带参数：保留原单帧 VOC 可视化。命令行：--dataset 选数据集，--index /
--sample-id / --limit / --all 选范围，--case-id 选场景，--output 才保存预测。
保存内容为索引指定路径的单通道类别 PNG 和 simulation.json 运行说明；
模拟图固定保留 GT ignore 掩码，导出目录可直接作为 eval.py 或 eval_boundary.py 的 --pred-dir。
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from calculate.third_party_process.scripts.label_boundary import (
    validate_dense_labels)
from calculate.third_party_process.tests.debug_voc_boundary_masks import load_first_voc_sample
from calculate.data import (SIMULATION_FORMAT, load_config, load_index, project_path,
                            read_gt, sha256, simulation_png_ignore)

# ID 固定，不随当前帧实际类别变化。每次 CLI 只生成一种场景，避免混合模型结果。
CASE_NAMES = (
    "reference_prediction", "small_shift", "large_shift", "partial_missing",
    "target_missing", "wrong_class", "all_fill_class", "random_perturbation",
)
DATASET_CONFIGS = {
    "voc2012": "calculate/configs/voc2012.json",
    "voc2012voc20": "calculate/configs/voc2012-VOC20.json",
    "voc20": "calculate/configs/voc2012-VOC20.json",
    "scannet25k": "calculate/configs/scannet25k.json",
    "pcontext59": "calculate/configs/pcontext59.json",
    "pcontext60": "calculate/configs/pcontext60.json",
    "coco_stuff171": "calculate/configs/coco_stuff171.json",
    "coco_object81": "calculate/configs/coco_object81.json",
    "ade20k_nb": "calculate/configs/ade20k_nb.json",
    "cityscapes19": "calculate/configs/cityscapes19.json",
}


def validate_class_id(class_id, num_classes, name):
    """检查模拟操作使用的类别编号；填充值也必须是合法预测类别。"""
    if (isinstance(class_id, (bool, np.bool_)) or not isinstance(class_id, (int, np.integer))
            or not 0 <= class_id < num_classes):
        raise ValueError(f"{name} 必须是 0..{num_classes - 1} 中的整数类别编号")


def prepare_prediction_labels(gt_labels, num_classes, *, ignore_index=-1):
    """参考图完整复制框架映射后的 GT，包括原位置的 ignore。"""
    gt = validate_dense_labels(gt_labels, num_classes, ignore_index=ignore_index, name="GT labels")
    return gt.astype(np.int32, copy=True)


def select_simulation_classes(gt_labels, num_classes, *, ignore_index=-1, background_id=None,
                              target_class_id=None, wrong_class_id=None):
    """按当前帧选择 (目标类别, 错分类别)，不依赖固定的飞机或 bird 编号。

    自动目标选最大非背景类，同面积取较小编号。无背景协议允许选中类别 0。
    自动错类优先选当前帧没有出现的非背景类。
    仅背景/全 ignore 时返回 (None, None)，目标相关场景保持参考预测。
    手动指定目标仍需在本帧存在；出错时列出实际存在的类别，避免悄悄换目标。
    """
    gt = validate_dense_labels(gt_labels, num_classes, ignore_index=ignore_index, name="GT labels")
    if background_id is not None:
        validate_class_id(background_id, num_classes, "background_id")
    present, counts = np.unique(gt[gt != ignore_index], return_counts=True)
    if wrong_class_id is not None:
        validate_class_id(wrong_class_id, num_classes, "wrong_class_id")
    if target_class_id is None:
        eligible = present != background_id
        if not eligible.any():
            return None, None
        target_class_id = int(present[eligible][np.argmax(counts[eligible])])
    else:
        validate_class_id(target_class_id, num_classes, "target_class_id")
        if target_class_id == background_id:
            raise ValueError("目标类别不能是背景")
        if target_class_id not in present:
            raise ValueError(f"本帧没有指定目标 {target_class_id}；实际 GT 类别为 {present.tolist()}。"
                             "设置 target_class_id=None 可自动选择。")
    if wrong_class_id is None:
        others = [c for c in range(num_classes) if c != target_class_id]
        preferred = [c for c in others if c != background_id and c not in present]
        preferred = preferred or [c for c in others if c != background_id] or others
        if not preferred:
            return int(target_class_id), None
        wrong_class_id = preferred[0]
    if wrong_class_id == target_class_id:
        raise ValueError("错误类别必须与目标类别不同")
    return int(target_class_id), int(wrong_class_id)


def shift_label_map(labels, num_classes, dx=0, dy=0, *, fill_class_id=0):
    """平移完整类别区域，空出来的位置填指定类别，超出图像的部分裁掉。

    dx>0 向右，dy>0 向下；不使用 np.roll，防止移出右边的轮廓从左边绕回来。
    """
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           for v in (dx, dy)):
        raise ValueError("dx 和 dy 必须是整数像素")
    labels = validate_dense_labels(labels, num_classes, name="prediction labels")
    validate_class_id(fill_class_id, num_classes, "fill_class_id")
    height, width = labels.shape
    shifted = np.full(labels.shape, fill_class_id, dtype=np.int32)
    if abs(dx) >= width or abs(dy) >= height:
        return shifted
    source_x = slice(max(0, -dx), min(width, width - dx))
    source_y = slice(max(0, -dy), min(height, height - dy))
    target_x = slice(max(0, dx), min(width, width + dx))
    target_y = slice(max(0, dy), min(height, height + dy))
    shifted[target_y, target_x] = labels[source_y, source_x]
    return shifted


def perturb_label_map(labels, num_classes, perturbation_factor=6.0, *,
                      smooth_sigma=12.0, random_seed=42, fill_class_id=0):
    """平滑随机扭曲完整类别区域，让区域边缘起伏，返回合法的预测标签图。

    perturbation_factor：位移场的最大向量长度，单位像素；0 表示完全不扰动。
    smooth_sigma：高斯平滑尺度，单位像素；越大波动越平缓，越小越细碎。
    random_seed：固定种子时复用相同波形，改变 factor 只改变其幅度。
    整张类别图共用一个形变场，最近邻保持一个像素一个类别。边界带留待评估器提取。
    """
    if not np.isfinite(perturbation_factor) or perturbation_factor < 0:
        raise ValueError("perturbation_factor 必须是有限非负数，单位为像素")
    if not np.isfinite(smooth_sigma) or smooth_sigma <= 0:
        raise ValueError("smooth_sigma 必须是有限正数，单位为像素")
    if (isinstance(random_seed, (bool, np.bool_))
            or not isinstance(random_seed, (int, np.integer)) or random_seed < 0):
        raise ValueError("random_seed 必须是非负整数")
    labels = validate_dense_labels(labels, num_classes, name="prediction labels").astype(np.int32)
    validate_class_id(fill_class_id, num_classes, "fill_class_id")
    if perturbation_factor == 0:
        return labels.copy()

    # 1. 分别产生 y、x 方向噪声，再平滑；相邻位置位移接近，形成波浪状形变。
    height, width = labels.shape
    rng = np.random.default_rng(random_seed)
    noise = rng.standard_normal((2, height, width))
    displacement = ndimage.gaussian_filter(noise, sigma=(0, smooth_sigma, smooth_sigma),
                                           mode="reflect")
    displacement -= displacement.mean(axis=(1, 2), keepdims=True)  # 去除整体平移分量。

    # 2. 按向量长度统一归一化，使每个采样位置的偏移长度均不超过 factor。
    max_length = float(np.hypot(displacement[0], displacement[1]).max())
    if max_length == 0:  # 例如 1×1 图片，没有空间生成局部波动。
        return labels.copy()
    displacement *= perturbation_factor / max_length

    # 3. 反向采样：每个输出像素到输入图找对应类别。最近邻不会生成新类别编号；
    #    图像外填指定类别，不会绕回另一侧。采样是离散的，极小幅度可能无变化。
    y, x = np.indices((height, width), dtype=np.float64)
    coordinates = np.array([y + displacement[0], x + displacement[1]])
    return ndimage.map_coordinates(labels, coordinates, order=0, mode="constant",
                                   cval=fill_class_id, prefilter=False).astype(np.int32)


def generate_prediction_cases(gt_labels, num_classes, *, target_class_id=None,
                              wrong_class_id=None, small_shift=3, large_shift=12,
                              missing_fraction=0.5, perturbation_factor=6.0,
                              smooth_sigma=1.0, random_seed=42,
                              ignore_index=-1, background_id=None, fill_class_id=None, case_ids=None):
    """返回 {场景名称: 完整预测类别图}；各数组独立，GT 不变。

    默认按当前帧自动选择目标和错类，可显式指定。missing_fraction 按目标
    区域像素数计算，从左侧替换；无目标时相关场景不改变参考预测。
    所有场景保持原 GT 的 ignore 位置。有效区内的空位和漏检必须给出有效类别。
    默认优先用背景；无背景时用本帧另一类，单类图退回错类。
    random_perturbation 使用 perturbation_factor 控制随机形变幅度（像素），
    smooth_sigma 控制波动尺度；random_seed 控制复现，同一 seed 得到同一波形。
    case_ids=None 保留原来的全部 8 种场景；传 [7] 等只计算指定场景，便于全量导出。
    """
    selected = set(range(len(CASE_NAMES))) if case_ids is None else set(case_ids)
    if not selected or any(isinstance(c, (bool, np.bool_))
                           or not isinstance(c, (int, np.integer))
                           or c not in range(len(CASE_NAMES)) for c in selected):
        raise ValueError("case_ids 必须是非空的 0..7 整数集合")
    reference = prepare_prediction_labels(gt_labels, num_classes, ignore_index=ignore_index)
    ignored = reference == ignore_index
    target_class_id, wrong_class_id = select_simulation_classes(
        reference, num_classes, ignore_index=ignore_index, background_id=background_id,
        target_class_id=target_class_id, wrong_class_id=wrong_class_id)
    if fill_class_id is None:
        fill_class_id = background_id
        if fill_class_id is None:
            others = np.unique(reference[~ignored & (reference != target_class_id)])
            fill_class_id = int(others[0]) if others.size else wrong_class_id
    if fill_class_id is None:  # 全 ignore 或单类别词表，没有可替换的其他类别。
        return {name: reference.copy() for i, name in enumerate(CASE_NAMES) if i in selected}
    validate_class_id(fill_class_id, num_classes, "fill_class_id")
    if selected.intersection((3, 4)) and target_class_id == fill_class_id:
        raise ValueError("漏检填充类别不能与目标类别相同")
    if not np.isfinite(missing_fraction) or not 0 <= missing_fraction <= 1:
        raise ValueError("missing_fraction 必须在 0..1 之间")
    target = (reference == target_class_id) if target_class_id is not None else np.zeros(reference.shape, dtype=bool)

    # 几何变换从 ignore 采样到有效区时模拟漏检，不能将 ignore 移入有效区。
    dense = reference.copy()
    dense[ignored] = fill_class_id
    cases = {}
    if 0 in selected:
        cases[CASE_NAMES[0]] = reference.copy()
    if 1 in selected:
        cases[CASE_NAMES[1]] = shift_label_map(dense, num_classes, dx=small_shift, fill_class_id=fill_class_id)
    if 2 in selected:
        cases[CASE_NAMES[2]] = shift_label_map(dense, num_classes, dx=large_shift, fill_class_id=fill_class_id)

    # 4. 将指定比例的目标区域改成填充类别。
    if 3 in selected:
        partial = reference.copy()
        coordinates = np.argwhere(target)  # 每行是 [y, x]。
        order = np.argsort(coordinates[:, 1], kind="stable")
        remove_count = int(round(len(coordinates) * missing_fraction))
        removed = coordinates[order[:remove_count]]
        partial[removed[:, 0], removed[:, 1]] = fill_class_id
        cases[CASE_NAMES[3]] = partial

    # 5. 整块目标区域改成填充类别，因此填充类别的边界也会变化。
    if 4 in selected:
        missing = reference.copy()
        missing[target] = fill_class_id
        cases[CASE_NAMES[4]] = missing

    # 6. 整块目标区域改成另一个类别；无目标时保持参考预测。
    if 5 in selected:
        wrong = reference.copy()
        if wrong_class_id is not None:
            wrong[target] = wrong_class_id
        cases[CASE_NAMES[5]] = wrong

    # 7. 全部有效区域预测为填充类别。
    if 6 in selected:
        cases[CASE_NAMES[6]] = np.full(reference.shape, fill_class_id, dtype=np.int32)

    # 8. 随机形变的是完整区域；不直接拉伸已生成的评价边界带。
    if 7 in selected:
        cases[CASE_NAMES[7]] = perturb_label_map(
            dense, num_classes, perturbation_factor, smooth_sigma=smooth_sigma,
            random_seed=random_seed, fill_class_id=fill_class_id)
    for prediction in cases.values():
        prediction[ignored] = ignore_index
    return cases


def create_prediction_figure(gt_map, cases, class_names, sample_id, *, results=None,
                             map_kind="labels", ignore_index=-1):
    """纯展示函数：显示输入区域图或已提取的边界图，不转换数据、不提边界、不算分。

    map_kind='labels'：区域类别图，两侧 ignore 均显示灰色。
    map_kind='boundaries'：评价边界图，-1 显示黑色。两种输入必须明确区分。
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if map_kind not in ("labels", "boundaries"):
        raise ValueError("map_kind 必须为 labels 或 boundaries")
    maps = [("GT labels" if map_kind == "labels" else "GT evaluation band", gt_map), *cases.items()]
    class_ids = sorted({int(c) for _, array in maps for c in np.unique(array)
                        if 0 <= c < len(class_names)})
    palette = np.array([[0.0, 0.75, 1.0], [1.0, 0.35, 0.05], [0.3, 0.85, 0.25],
                        [0.8, 0.25, 0.9], [1.0, 0.85, 0.0]])
    colors = {c: palette[i % len(palette)] for i, c in enumerate(class_ids)}
    columns = 3 if len(maps) == 9 else min(4, len(maps))
    rows = (len(maps) + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.7 * rows), squeeze=False)
    for axis, (name, array) in zip(axes.flat, maps):
        colored = np.zeros((*array.shape, 3))
        if map_kind == "labels":
            colored[array == ignore_index] = 0.55
        for c in class_ids:
            colored[array == c] = colors[c]
        axis.imshow(colored, interpolation="nearest")
        title = name.replace("_", " ")
        if results is not None and name in results:
            mean = results[name]["summary"]["mBoundaryIoU"]
            title += f"\nmBoundaryIoU={mean:.4f}" if mean is not None else "\nmBoundaryIoU=N/A"
        axis.set_title(title, fontsize=11)
    for axis in axes.flat:
        axis.set_axis_off()
    legend = [Patch(facecolor=colors[c], label=f"{c}: {class_names[c]}") for c in class_ids]
    legend.append(Patch(facecolor="0.55" if map_kind == "labels" else "black",
                        label=f"{ignore_index}: ignore" if map_kind == "labels" else "-1: no boundary"))
    legend_columns = min(len(legend), 2 * columns)
    figure.legend(handles=legend, loc="lower center", ncol=legend_columns)
    legend_rows = (len(legend) + legend_columns - 1) // legend_columns
    figure.suptitle(f"{sample_id} | {'region labels' if map_kind == 'labels' else 'evaluation boundary bands'}"
                   " | synthetic predictions")
    # 两行标题含指标值；明确留出行间距，防止第二行标题被上一行图像盖住。
    figure.set_figheight(3.7 * rows + 0.3 * (legend_rows - 1))
    figure.subplots_adjust(left=0.02, right=0.98, bottom=0.3 * legend_rows / figure.get_figheight(), top=0.88,
                           wspace=0.06, hspace=0.45)
    return figure


def preview_default_sample():
    """无参数运行时保留原来的 VOC 首帧、8 场景和交互可视化。"""
    config, row, _, gt = load_first_voc_sample(index=0)
    target_id, wrong_id = select_simulation_classes(
        gt, len(config["classes"]), ignore_index=config["ignore_index"], background_id=0)
    if target_id is None:
        print("当前帧无非填充目标（仅背景或全 ignore），漏检和错类场景保持参考预测。")
    else:
        print(f"自动目标={target_id}:{config['classes'][target_id]}，"
              f"错类={wrong_id}:{config['classes'][wrong_id]}")
    # 在这里修改参数，就可以生成不同程度的错误；不需要修改 GT 文件。
    perturbation_factor, smooth_sigma, random_seed = 30.0, 12.0, 42
    cases = generate_prediction_cases(gt, len(config["classes"]),
                                      target_class_id=target_id, wrong_class_id=wrong_id,
                                      small_shift=3, large_shift=12, missing_fraction=0.5,
                                      perturbation_factor=perturbation_factor,
                                      smooth_sigma=smooth_sigma, random_seed=random_seed,
                                      ignore_index=config["ignore_index"], background_id=0)
    print(f"样本={row['id']}，已在内存生成 {len(cases)} 种完整类别预测。")
    print("保留 GT ignore；partial_missing 将一半所选目标区域改为背景。")
    print(f"random_perturbation：最大位移{perturbation_factor}px，"
          f"平滑尺度{smooth_sigma}px，种子{random_seed}。")
    preview_prediction(gt, cases, config, row["id"], show=True)


def preview_prediction(gt, cases, config, sample_id, *, show=False, save_preview=None):
    """先保存可查看的预览，再按需等待 GUI；无窗口后端直接返回。"""
    import matplotlib
    if not show:
        # 保存预览无需 GUI；即使机器的默认 GUI 后端不可用也能绘图。
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if save_preview is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        safe_id = sample_id.replace("/", "_").replace("\\", "_")
        save_preview = PROJECT_ROOT / "test/outputs/simulation_previews" / f"{safe_id}_{stamp}.png"
    else:
        save_preview = project_path(save_preview)
    if save_preview.suffix.lower() != ".png":
        raise ValueError("--save-preview 必须是 PNG 文件路径")
    save_preview.parent.mkdir(parents=True, exist_ok=True)
    figure = create_prediction_figure(gt, cases, config["classes"], sample_id,
                                      map_kind="labels", ignore_index=config["ignore_index"])
    try:
        with save_preview.open("xb") as handle:
            figure.savefig(handle, format="png", dpi=140, bbox_inches="tight")
        print(f"预览图已保存：{save_preview.resolve()}（彩色展示图，不是评价标签）", flush=True)
        if show:
            backend = matplotlib.get_backend()
            if figure.canvas.required_interactive_framework is None:
                print(f"Matplotlib backend={backend} 无桌面窗口；请在编辑器中打开上述 PNG。", flush=True)
            else:
                print(f"Matplotlib backend={backend}：正在等待预览窗口关闭。"
                      "调试器停在 show 是窗口事件循环；无窗口需求请仅使用 --save-preview。", flush=True)
                # 结果可以正常输出，浏览结果暂且保存至：{工作空间}/test/outputs/simulation_previews
                # 正式预测模拟结果保存至目录：{工作空间}/calculate/runs
                # plt.show(block=True)
    finally:
        plt.close(figure)
    return save_preview


def parse_arguments(argv=None):
    """解析数据集、范围、场景和保存参数；全量必须显式指定 --all。"""
    parser = argparse.ArgumentParser(
        description="按固定验证集生成模拟预测标签；不算指标，--output 才写文件。",
        epilog="case ID: " + "; ".join(f"{i}={name}" for i, name in enumerate(CASE_NAMES)))
    parser.add_argument("--dataset", choices=DATASET_CONFIGS, default="voc2012")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--index", type=int, help="固定名单中一个样本的序号，从 0 开始；默认 0")
    scope.add_argument("--sample-id", help="固定名单中的精确样本 ID")
    scope.add_argument("--limit", type=int, help="固定名单前 N 帧（小批量）")
    scope.add_argument("--all", action="store_true", help="完整固定验证集，逐帧处理")
    parser.add_argument("--case-id", type=int, choices=range(len(CASE_NAMES)), default=7)
    parser.add_argument("--output", help="新预测目录；相对路径以项目根目录为基准；不允许覆盖")
    parser.add_argument("--show", action="store_true", help="保存单帧预览并弹窗；等待窗口关闭，无 GUI 时仅保存")
    parser.add_argument("--save-preview", help="保存单帧彩色预览 PNG；单独使用时不弹窗，不覆盖已有文件")
    parser.add_argument("--fill-class-id", type=int, help="有效区的漏检和空位填充类，默认用背景或其他类，始终保留 GT ignore")
    parser.add_argument("--target-class-id", type=int, help="默认每帧自动选目标；手动指定的类别必须在该帧存在")
    parser.add_argument("--wrong-class-id", type=int, help="默认自动选错类，使用内部编号")
    parser.add_argument("--small-shift", type=int, default=3)
    parser.add_argument("--large-shift", type=int, default=12)
    parser.add_argument("--missing-fraction", type=float, default=0.5)
    parser.add_argument("--perturbation-factor", type=float, default=30.0, help="随机形变最大位移，px")
    parser.add_argument("--smooth-sigma", type=float, default=12.0, help="形变平滑尺度，px")
    parser.add_argument("--random-seed", type=int, default=42, help="每帧使用相同种子，单帧/批量结果一致")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于 0")
    if args.index is not None and args.index < 0:
        parser.error("--index 必须大于等于 0")
    if not np.isfinite(args.missing_fraction) or not 0 <= args.missing_fraction <= 1:
        parser.error("--missing-fraction 必须在 0..1 之间")
    if not np.isfinite(args.perturbation_factor) or args.perturbation_factor < 0:
        parser.error("--perturbation-factor 必须是有限非负数")
    if not np.isfinite(args.smooth_sigma) or args.smooth_sigma <= 0 or args.random_seed < 0:
        parser.error("--smooth-sigma 必须是有限正数，--random-seed 必须非负")
    return args


def select_samples(rows, args):
    """只筛选固定名单，不修改它；支持精确单帧、前 N 帧、全量。"""
    if args.sample_id is not None:
        selected = [row for row in rows if row["id"] == args.sample_id]
        if not selected:
            raise ValueError(f"固定名单没有样本：{args.sample_id}")
        return selected
    if args.all:
        return rows
    if args.limit is not None:
        if args.limit > len(rows):
            raise ValueError(f"--limit 超过固定名单长度 {len(rows)}")
        return rows[:args.limit]
    index = 0 if args.index is None else args.index
    if not 0 <= index < len(rows):
        raise ValueError(f"--index 必须为 0..{len(rows) - 1}")
    return [rows[index]]


def prediction_output_path(output, row):
    """沿用索引 prediction 路径，保留 ScanNet 场景子目录，不用样本名自行拼接。"""
    relative = Path(row["prediction"])
    if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() != ".png":
        raise ValueError(f"索引 prediction 必须为目录内的相对 PNG 路径：{relative}")
    target = output / relative
    if not target.resolve().is_relative_to(output.resolve()):
        raise ValueError(f"预测路径超出输出目录：{target}")
    return target


def save_prediction_labels(path, prediction, num_classes, expected_shape, *, ignore_index=-1):
    """模拟图在内存中使用配置的 ignore，写入 PNG 时使用保留编号。"""
    labels = validate_dense_labels(prediction, num_classes, ignore_index=ignore_index, name="prediction")
    if labels.shape != expected_shape:
        raise ValueError(f"预测尺寸 {labels.shape} 与 GT {expected_shape} 不一致")
    sentinel = simulation_png_ignore(num_classes)
    encoded = np.where(labels == ignore_index, sentinel, labels).astype(
        np.uint8 if sentinel == 255 else np.uint16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:  # 单文件也禁止覆盖。
        Image.fromarray(encoded).save(handle, format="PNG")


def run_simulation(args):
    """复用 data.py 读取映射后 GT，逐帧模拟；可导出供 eval_boundary.py 直接读取。

    一次运行一个 case、一个预测目录。仅保存当前帧数组，不积存全量样本。
    simulation.json 记录范围、内部编号、参数及运行状态，失败的导出不会标为完成。
    """
    config_path = project_path(DATASET_CONFIGS[args.dataset])
    config = load_config(config_path)
    rows = select_samples(load_index(config), args)
    save_preview = getattr(args, "save_preview", None)
    if (args.show or save_preview) and len(rows) != 1:
        raise ValueError("--show/--save-preview 仅支持单帧，批量导出请去掉预览参数")
    if save_preview:
        preview_path = project_path(save_preview)
        if preview_path.suffix.lower() != ".png":
            raise ValueError("--save-preview 必须是 PNG 文件路径")
        if preview_path.exists():
            raise FileExistsError(preview_path)
    num_classes = len(config["classes"])
    classes = config["classes"]
    background_id = classes.index("background") if "background" in classes else None
    if args.fill_class_id is not None:
        validate_class_id(args.fill_class_id, num_classes, "fill_class_id")
    parameters = dict(target_class_id=args.target_class_id, wrong_class_id=args.wrong_class_id,
                      small_shift=args.small_shift, large_shift=args.large_shift,
                      missing_fraction=args.missing_fraction, perturbation_factor=args.perturbation_factor,
                      smooth_sigma=args.smooth_sigma, random_seed=args.random_seed,
                      ignore_index=config["ignore_index"], background_id=background_id,
                      fill_class_id=args.fill_class_id)
    case_name = CASE_NAMES[args.case_id]
    output = project_path(args.output).resolve() if args.output else None
    # 生成匹配同一范围的评估命令；单序号转成 sample-id，前 N 帧对应 --limit N。
    eval_command = [sys.executable, "-B", str(PROJECT_ROOT / "calculate/third_party_process/scripts/eval_boundary.py"),
                    "--config", str(config_path), "--pred-dir", str(output)] if output else None
    if output:
        paths = [prediction_output_path(output, row) for row in rows]
        if save_preview and project_path(save_preview).resolve() in [p.resolve() for p in paths]:
            raise ValueError("彩色预览不能与预测标签使用同一路径")
        if len(set(paths)) != len(paths):
            raise ValueError("固定名单中存在重复的 prediction 路径")
        if args.limit is not None:
            eval_command += ["--limit", str(args.limit)]
        elif not args.all:
            eval_command += ["--sample-id", rows[0]["id"]]
        output.mkdir(parents=True, exist_ok=False)
    metadata = dict(status="running", dataset=config["dataset"], config=config,
                    case_id=args.case_id, case_name=case_name, parameters=parameters,
                    arguments=vars(args), selected_samples=len(rows), processed_samples=0,
                    simulation_format=SIMULATION_FORMAT, png_ignore_id=simulation_png_ignore(num_classes),
                    encoding="single-channel PNG; evaluation IDs 0..C-1 and png_ignore_id at GT ignore",
                    index_sha256=sha256(project_path(config["index"]).read_bytes()),
                    script_sha256=sha256(Path(__file__).read_bytes()),
                    samples=[dict(id=row["id"], prediction=row["prediction"]) for row in rows],
                    evaluation_command=eval_command)

    def save_metadata():
        if output:
            (output / "simulation.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"{args.dataset}: {len(rows)} 帧，case {args.case_id}={case_name}，"
          f"背景 ID={background_id}，保留 ignore={config['ignore_index']}，"
          f"PNG ignore={metadata['png_ignore_id']}")
    try:
        save_metadata()
        for number, row in enumerate(rows, 1):
            gt = read_gt(config, row)  # 与正式评估读取同一份 GT，核对哈希、转换类别编号。
            cases = generate_prediction_cases(gt, num_classes, case_ids=[args.case_id], **parameters)
            prediction = cases[case_name]
            if output:
                save_prediction_labels(prediction_output_path(output, row), prediction, num_classes,
                                       gt.shape, ignore_index=config["ignore_index"])
            metadata["processed_samples"] = number
            if number == 1 or number % 100 == 0 or number == len(rows):
                print(f"{number}/{len(rows)} {row['id']} shape={prediction.shape}")
        metadata["status"] = "complete"
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        save_metadata()
    if output:
        print(f"模拟预测目录：{output}\n下一步评估命令（会保存指标结果）：\n{shlex.join(eval_command)}")
    else:
        print("未指定 --output，仅在内存生成模拟预测；未保存可用于评价的标签 PNG。", flush=True)
    # 模拟生成/导出已完成且状态已落盘，再进入可选 GUI 事件循环。
    if args.show or save_preview:
        preview_prediction(gt, cases, config, row["id"], show=args.show, save_preview=save_preview)
    return metadata


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    if not arguments:
        preview_default_sample()
    else:
        run_simulation(parse_arguments(arguments))


if __name__ == "__main__":
    main()
