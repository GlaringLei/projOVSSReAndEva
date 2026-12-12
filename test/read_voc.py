"""学习 VOC 数据读取：sample 看一张图，check 检查全集，stats 统计 VOC20。"""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

# 本示例直接复用 calculate/data.py；不复制它的标签读取/映射逻辑。
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "calculate"))
from data import load_config, load_index, project_path, read_gt, sha256


def read_sample(config, row):
    """一条索引记录 → RGB 数组 (H,W,3) + GT 数组 (H,W)。"""
    # data.py 提供路径和标签接口；Pillow 负责读取原始 RGB 图片。
    image_path = project_path(config["data_root"]) / row["image"]
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"))  # 解码全部像素，文件损坏会在这里报错。
    gt = read_gt(config, row)  # 核对 GT 校验值、检查原始 ID、执行配置映射。
    if rgb.shape[:2] != gt.shape:
        raise ValueError(f"RGB {rgb.shape[:2]} 与 GT {gt.shape} 尺寸不一致")
    return rgb, gt


def show_sample(config, row, output):
    """打印形状、类别、像素对应关系，并保存直观的对照图。"""
    rgb, gt = read_sample(config, row)
    print(f"样本：{row['id']}\n图片：{row['image']}\n真值：{row['gt']}")
    print(f"RGB: shape={rgb.shape}, dtype={rgb.dtype}；GT: shape={gt.shape}, dtype={gt.dtype}")
    print("同一个 (y, x)：RGB 给颜色，GT 给语义类别编号。")
    legend = []
    for label, count in zip(*np.unique(gt, return_counts=True)):
        name = "ignore" if label == 255 else config["classes"][label]
        points = np.argwhere(gt == label)
        y, x = points[len(points) // 2]
        print(f"  ID={label:3d} {name:12s} 像素={count:7d}；"
              f"示例(y={y}, x={x}): RGB={rgb[y, x].tolist()}, GT={gt[y, x]}")
        legend.append(f"{label}: {name} ({count} px)")

    # GT 用数值算分；这里只把编号查成颜色，方便人眼观察，不能拿彩色图当预测。
    # VOC 原始 PNG 带调色板。255 单独显示为白色，0 背景保持黑色。
    with Image.open(project_path(config["data_root"]) / row["gt"]) as original:
        palette = original.getpalette()
    if palette is None or len(palette) < 768:
        raise ValueError("示例可视化需要 VOC 原始调色板 PNG；不影响 read_gt 的整数读取")
    colors = np.array(palette[:768], dtype=np.uint8).reshape(256, 3)
    colors[255] = (255, 255, 255)
    colored_gt = colors[gt]
    overlay = rgb.copy()
    foreground = (gt >= 1) & (gt <= 20)
    overlay[foreground] = (0.55 * rgb[foreground] + 0.45 * colored_gt[foreground]).astype(np.uint8)
    overlay[gt == 255] = (255, 255, 255)
    h, w = gt.shape
    canvas = Image.new("RGB", (3 * w, h + 45 + 18 * len(legend)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, panel) in enumerate(zip(
            ["RGB image", "GT class colors", "Foreground overlay"], [rgb, colored_gt, overlay])):
        canvas.paste(Image.fromarray(panel), (i * w, 25))
        draw.text((i * w + 8, 6), title, fill="black")
    for i, line in enumerate(legend):
        draw.text((8, h + 33 + 18 * i), line, fill="black")
    path = output / f"{row['id']}_preview.png"
    canvas.save(path)
    print(f"对照图：{path}")


def check_all(config, rows, output):
    """完整检查固定验证集，同时累加统计；有任何失败就不生成可信统计报告。"""
    root = project_path(config["data_root"])
    split_path = root / "ImageSets/Segmentation/val.txt"
    index_path = project_path(config["index"])
    split_bytes = split_path.read_bytes()
    index = json.loads(index_path.read_text())
    # 不通过随机抽样或跳过坏图来凑出报告；要求完整官方 val 的 1449 条及原顺序。
    if len(rows) != 1449 or [r["id"] for r in rows] != split_bytes.decode().split():
        raise ValueError("索引必须与完整 VOC2012 Segmentation val（1449 张）逐项一致")
    if sha256(split_bytes) != index["source_split_sha256"]:
        raise ValueError("官方划分文件相对建立索引时发生变化")
    pixels = np.zeros(256, dtype=np.int64)
    images = np.zeros(256, dtype=np.int64)
    total_pixels, passed, failures = 0, 0, []
    for number, row in enumerate(rows, 1):
        try:
            rgb, gt = read_sample(config, row)
            counts = np.bincount(gt.ravel(), minlength=256)
            if counts.sum() != rgb.shape[0] * rgb.shape[1]:
                raise ValueError("标签计数与图像像素总量不一致")
            pixels += counts
            images += counts > 0  # 一张图可以包含多个类；这里统计出现图片数，不是物体数。
            total_pixels += gt.size
            passed += 1
        except Exception as exc:
            failures.append(dict(id=row["id"], image=row["image"], gt=row["gt"], error=str(exc)))
        if number == 1 or number % 100 == 0 or number == len(rows):
            print(f"检查 {number}/{len(rows)}：通过 {passed}，失败 {len(failures)}", flush=True)

    # 可复核的分母：全部像素 = 20 类前景 + 背景 + ignore；有效像素不含 ignore。
    foreground = int(pixels[1:21].sum())
    background, ignored = int(pixels[0]), int(pixels[255])
    if foreground + background + ignored != total_pixels:
        raise ValueError("像素总量校验失败")
    validation = dict(
        status="passed" if not failures else "failed", dataset=config["dataset"],
        indexed_images=len(rows), passed_images=passed, failed_images=len(failures), failures=failures,
        all_pixels=int(total_pixels), foreground_pixels=foreground, background_pixels=background,
        ignore_pixels=ignored, valid_pixels=foreground + background,
        index_sha256=sha256(index_path.read_bytes()), split_sha256=sha256(split_bytes),
        config=config, script_sha256=sha256(Path(__file__).read_bytes()),
        data_code_sha256=sha256((PROJECT / "calculate/data.py").read_bytes()),
        python=sys.executable, packages={name: importlib.metadata.version(name) for name in ("numpy", "Pillow")},
        created_utc=datetime.now(timezone.utc).isoformat())
    (output / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n")
    if failures:
        raise RuntimeError(f"有 {len(failures)} 张失败，仅保存 validation.json，不生成类别报告")
    return pixels, images, validation


def write_stats(config, pixels, images, validation, output):
    """VOC20 = 20 个前景类别的 GT 分布；不是 VOC20 mIoU，也不修改 VOC21 配置。"""
    rows = []
    for label in range(1, 21):
        rows.append(dict(
            id=label, name=config["classes"][label], images=int(images[label]),
            image_pct=round(100 * int(images[label]) / validation["passed_images"], 6),
            pixels=int(pixels[label]),
            valid_pixel_pct=round(100 * int(pixels[label]) / validation["valid_pixels"], 6),
            foreground_pixel_pct=round(100 * int(pixels[label]) / validation["foreground_pixels"], 6)))
    with (output / "voc20_classes.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# VOC2012 验证集：VOC20 前景类别统计", "",
             f"完整检查 {validation['passed_images']} 张，失败 0 张；未缩放、未随机抽样。",
             "检查包括：索引与官方划分一致、图片可解码、GT 校验值及标签合法、图像与 GT 同尺寸。",
             "这能确认读取与统计一致性，不代替人工核实标注语义，也不是模型精度报告。", "",
             f"- 总像素：{validation['all_pixels']:,}",
             f"- 前景（1–20）：{validation['foreground_pixels']:,}",
             f"- 背景（0）：{validation['background_pixels']:,}，出现于 {images[0]} 张图",
             f"- 忽略（255）：{validation['ignore_pixels']:,}，出现于 {images[255]} 张图", "",
             "出现图片数：至少有一个该类像素的图片数量；一图可有多类，不能相加当作总图片数。",
             "像素占比按全集像素累计：有效像素包括背景、排除 ignore；前景像素只包含 1–20。",
             "类别面积不等于物体数量；语义标签不能据此统计实例数。", "",
             "| ID | 类别 | 出现图片数 | 像素数 | 占有效像素 % | 占前景像素 % |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['id']} | {r['name']} | {r['images']} | {r['pixels']:,} | "
                     f"{r['valid_pixel_pct']:.4f} | {r['foreground_pixel_pct']:.4f} |")
    lines += ["", "详细检查、配置和内容校验值见 [validation.json](validation.json)；",
              "可用表格软件打开 [voc20_classes.csv](voc20_classes.csv)。", ""]
    (output / "voc20_report.md").write_text("\n".join(lines))
    print(f"可信统计报告：{output / 'voc20_report.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sample", "check", "stats"), default="sample")
    parser.add_argument("--sample-id", default="2007_000033", help="sample 模式展示的索引 ID")
    parser.add_argument("--output", type=Path, help="新的输出目录；默认自动生成，避免旧报告混入")
    args = parser.parse_args()
    # 调用 data.py 的第一步：读配置（规则）和索引（名单），此时尚未读取任何像素。
    config = load_config(PROJECT / "calculate/configs/voc2012.json")
    rows = load_index(config)
    if config["source_label_ids"] != list(range(21)) or config["ignore_index"] != 255:
        raise ValueError("本学习脚本要求标准 VOC 0..20、ignore=255 配置")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or Path(__file__).parent / "outputs" / f"voc_{args.mode}_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    if args.mode == "sample":
        row = next((r for r in rows if r["id"] == args.sample_id), None)
        if row is None:
            parser.error(f"索引中没有该样本：{args.sample_id}")
        show_sample(config, row, output)
    else:
        pixels, images, validation = check_all(config, rows, output)
        if args.mode == "stats":
            write_stats(config, pixels, images, validation, output)
    print(f"输出目录：{output}")


if __name__ == "__main__":
    main()
