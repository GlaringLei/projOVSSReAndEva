"""Freeze v2 val frames with the complete original NYU40 vocabulary (IDs 1..40)."""
# 本脚本把“验证场景名单”展开为“逐帧评估名单”。
# 输入：scannetv2_val.txt、scannet_frames_25k，以及 scannet25k.json 配置。
# 输出：本目录下的 val_index.json；图片与真值仅记录路径，不复制、不修改。
# 当前配置保留完整 NYU40；具体 1..40 → 0..39 的编号转换在 data.py 中进行。
import argparse
from pathlib import Path
import sys

# 按脚本位置定位根目录，使从项目根目录或本目录启动都能找到公共模块。
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "calculate"))
from data import build_index, load_config, project_path


def main():
    # 1. 选择配置，并明确是否允许覆盖发生变化的旧索引。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "calculate/configs/scannet25k.json")
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace a changed index")
    args = parser.parse_args()

    # 2. 读取官方 v2 验证场景名单，保持原顺序；重复场景直接报错。
    # ScanNet 按场景划分，而非从所有帧中随机抽验证图片。
    config = load_config(args.config)
    root = project_path(config["data_root"])
    split = root / "metadata/official/scannetv2_val.txt"
    scenes = split.read_text().split()
    if len(set(scenes)) != len(scenes):
        raise ValueError("duplicate validation scenes")

    # 3. 对每个验证场景列出 25k 子集实际包含的 RGB 帧。
    # 先保持场景顺序，再按帧文件名排序，确保每次生成的名单顺序一致。
    # 某个场景没有图片时直接报错，避免悄悄缩小评估范围。
    pairs = []
    for scene in scenes:
        folder = root / "scannet_frames_25k" / scene
        images = sorted((folder / "color").glob("*.jpg"))
        if not images:
            raise FileNotFoundError(f"no 25k validation frames: {folder}")
        for image in images:
            # label/ 下才是语义真值；不使用 instance/、depth/ 或 pose/。
            # 25k 的语义 PNG 已是 NYU40，不再做原始 ScanNet ID → NYU40 转换。
            gt = folder / "label" / (image.stem + ".png")
            # 使用 scene/frame 作为样本 ID，避免不同场景的同名帧相互覆盖。
            # 统一存相对路径；未来预测也应保存成 <scene>/<frame>.png。
            pairs.append((f"{scene}/{image.stem}", image.relative_to(root).as_posix(),
                          gt.relative_to(root).as_posix()))

    # 4. 与 VOC 共用索引写入逻辑，绑定原始真值的校验值和类别映射。
    # 所以 calculate/eval.py 不需要为两个数据集各写一套运行流程。
    build_index(config, pairs, split, args.overwrite)


if __name__ == "__main__":
    main()
