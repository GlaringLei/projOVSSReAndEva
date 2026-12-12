"""第 1 课：调用 data.py，读取一张 VOC 图片及其 GT。直接运行，无需参数。"""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

# 准备：让 Python 能找到 calculate/data.py。
# 本文件在 项目/test/tutoring/ 下，parents[2] 就是项目根目录。
# 这里只导入现有函数，不重新写一套数据读取代码。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# `sys.path` 是 Python 的模块搜索路径列表；
# `sys.path.insert(0, 某个目录)` = 把这个目录插到搜索列表最前面，优先在这里找模块。
sys.path.insert(0, str(PROJECT_ROOT / "calculate"))
from data import load_config, load_index, project_path, read_gt


def main():
    # 第 1 步：读“规则”。config 是字典，里面是路径、类别名称和 ignore 编号。
    # 此时没有读取图片像素。可在下一条 print 上打断点，展开 config 看内容。
    config_path = PROJECT_ROOT / "calculate/configs/voc2012.json"
    config = load_config(config_path)
    print("[1] 数据集：", config["dataset"])
    print("    类别数：", len(config["classes"]), "；忽略编号：", config["ignore_index"])

    # 第 2 步：读“名单”。rows 是列表，每个元素是一个样本的信息字典。
    # row = rows[0] 只取第一条记录，还不是读取第一张图的像素。
    # 想换图时可改成 rows[1]、rows[2]；不要修改 val_index.json。
    rows = load_index(config)
    row = rows[0]
    print("[2] 名单长度：", len(rows), "；当前样本：", row["id"])
    print("    图片相对路径：", row["image"])
    print("    GT 相对路径：", row["gt"])

    # 第 3 步：找到原图。project_path 把配置里的相对路径拼成项目下的完整路径。
    # 注意 / 是 pathlib 的路径拼接操作，这里不是数学除法。
    data_root = project_path(config["data_root"])
    image_path = data_root / row["image"]
    gt_path = data_root / row["gt"]
    print("[3] 图片完整路径：", image_path)
    print("    GT 完整路径：", gt_path)

    # 第 4 步：读原图像素。data.py 没有 RGB 读取函数，这一步使用 Pillow。
    # rgb 是 NumPy 数组，形状为 (高, 宽, 3)，最后一维是 R、G、B 三种颜色。
    # with 退出后文件会关闭，但 np.array 已把像素读进内存，可继续使用 rgb。
    with Image.open(image_path) as image:
        rgb = np.array(image.convert("RGB"))
    print("[4] RGB 的形状：", rgb.shape, "；数据类型：", rgb.dtype)

    # 第 5 步：用 data.py 读 GT。建议在下一行打断点，按 F11 进入 read_gt。
    # read_gt 内部：read_label 核对文件内容、读取整数标签 → map_gt_labels 对齐编号。
    # 返回 gt 的形状是 (高, 宽)，每个位置只有一个类别编号，而不是 RGB 颜色。
    # VOC 保留 0..20，255 忽略；原始 PNG 不会被改写。
    gt = read_gt(config, row)
    print("[5] GT 的形状：", gt.shape, "；数据类型：", gt.dtype)
    assert rgb.shape[:2] == gt.shape, "图片与 GT 的高、宽必须一致"

    # 第 6 步：同一坐标，看“颜色”和“类别”的区别。
    # 数组按 [y, x] 索引；// 是整除，这里取图片中央的一个像素。
    y, x = gt.shape[0] // 2, gt.shape[1] // 2
    label_id = int(gt[y, x])
    if label_id == config["ignore_index"]:
        label_name = "ignore（不参与评价）"
    else:
        label_name = config["classes"][label_id]
    print(f"[6] 坐标 (y={y}, x={x})：RGB={rgb[y, x].tolist()}；GT={label_id}，含义={label_name}")

    # 第 7 步：只看这一张 GT 中出现过哪些编号，每个编号占多少像素。
    # 拆开写，方便观察：labels[i] 对应 counts[i]；不涉及 RGB 颜色统计。
    labels, counts = np.unique(gt, return_counts=True)
    print("[7] 出现的编号：", labels)
    print("    对应像素数：", counts)
    for label, count in zip(labels, counts):
        name = "ignore" if label == config["ignore_index"] else config["classes"][label]
        print(f"    {label:3d} → {name:12s}：{count} 个像素")
    assert int(counts.sum()) == gt.size, "所有标签的计数之和应等于整张图的像素数"
    print("读取完成。本课只读取一个样本并打印结果，不生成文件。")


if __name__ == "__main__":
    main()
