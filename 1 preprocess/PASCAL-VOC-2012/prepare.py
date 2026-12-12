"""Freeze official VOC2012 Segmentation val; keep GT IDs 0..20 and ignore 255."""
# 本脚本只负责生成 VOC 的固定“评估名单”，不运行模型、不计算指标。
# 输入：calculate/configs/voc2012.json，以及原数据集中的官方 val.txt。
# 输出：本目录下的 val_index.json，记录图片、真值和预期预测文件名。
# 图片和真值仍留在原位置；这里不复制数据、不改写 PNG，也不随机抽样。
import argparse
from pathlib import Path
import sys

# 从脚本自身位置寻找项目根目录，而不是依赖终端当前所在目录。
# 临时加入 calculate 的导入路径，复用公共的数据处理函数；无需安装项目包。
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "calculate"))
from data import build_index, load_config, project_path


def main():
    # 1. 读取命令行选项。日常使用默认配置即可；--config 可指定另一份配置。
    # --overwrite 只允许替换发生变化的索引，不会覆盖原始数据集。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "calculate/configs/voc2012.json")
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace a changed index")
    args = parser.parse_args()

    # 2. 严格采用语义分割的验证集划分，保留官方文件中的样本顺序。
    # 不使用检测任务的划分，也不将 train/trainval 混入 val。
    config = load_config(args.config)
    split = project_path(config["data_root"]) / "ImageSets/Segmentation/val.txt"
    ids = split.read_text().split()

    # 3. 一个样本组成 (样本ID, 图片相对路径, 真值相对路径)。
    # SegmentationClass 是语义类别标签；SegmentationObject 是实例标签，不能混用。
    # VOC 磁盘标签 0..20 保留；磁盘 ignore=255 在 data.py 中统一为 -1。
    pairs = [(sid, f"JPEGImages/{sid}.jpg", f"SegmentationClass/{sid}.png") for sid in ids]

    # 4. 公共函数检查重复/缺失样本，记录真值校验值，并写出统一格式的索引。
    # 后续更换 DeCLIP/CorrCLIP 时继续使用同一份名单，无需重新生成。
    build_index(config, pairs, split, args.overwrite)


if __name__ == "__main__":
    # 仅直接运行本文件时执行；被其他脚本导入时不会自动生成索引。
    main()
