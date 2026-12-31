"""按 Cityscapes 验证名单配对左相机 RGB 与已有的 19 类 trainId 标注。"""
import argparse
from pathlib import Path
import re
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from calculate.data import build_index, load_config

SPLIT = Path(__file__).resolve().with_name("val.txt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "calculate/configs/cityscapes19.json")
    parser.add_argument("--overwrite", action="store_true", help="允许替换内容发生变化的索引")
    args = parser.parse_args()
    config = load_config(args.config)

    # val.txt 按 leftImg8bit/val 的城市目录和帧名排序，保留序列号与帧号的前导零。
    ids = SPLIT.read_text(encoding="ascii").splitlines()
    if len(ids) != 500 or ids != sorted(set(ids)):
        raise ValueError(f"Expected 500 ordered, unique Cityscapes validation IDs: {SPLIT}")
    pairs = []
    for sid in ids:
        if not re.fullmatch(r"(frankfurt|lindau|munster)/\1_[0-9]{6}_[0-9]{6}", sid):
            raise ValueError(f"Invalid Cityscapes validation ID: {sid}")
        pairs.append((sid, f"leftImg8bit/val/{sid}_leftImg8bit.png",
                      f"gtFine/val/{sid}_gtFine_labelTrainIds.png"))
    build_index(config, pairs, SPLIT, args.overwrite)


if __name__ == "__main__":
    main()
