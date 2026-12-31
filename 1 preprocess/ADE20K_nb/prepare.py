"""按 ADEChallengeData2016 的验证名单建立无背景索引，直接引用原始语义 PNG。"""
import argparse
import csv
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from calculate.data import build_index, load_config, project_path, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "calculate/configs/ade20k_nb.json")
    parser.add_argument("--overwrite", action="store_true", help="允许替换内容发生变化的索引")
    args = parser.parse_args()
    config = load_config(args.config)
    root = project_path(config["data_root"])

    # Name 列可含多个同义词。保留首个完整名称，例如 chest of drawers。
    vocab = config["label_vocabulary"]
    source = root / vocab["source"]
    blob = source.read_bytes()
    if sha256(blob) != vocab["sha256"]:
        raise ValueError(f"ADE20K vocabulary changed: {source}")
    rows = csv.DictReader(blob.decode("utf-8").splitlines(), delimiter="\t")
    labels = [(int(row["Idx"]), row["Name"].split(",", 1)[0].strip()) for row in rows]
    if labels != list(zip(config["source_label_ids"], config["classes"])):
        raise ValueError(f"ADE20K class IDs or names differ from {source}")

    # sceneCategories.txt 同时列出训练和验证图像。只取首列 ID，场景名不参与分割。
    split = root / "sceneCategories.txt"
    ids = [line.split()[0] for line in split.read_text(encoding="utf-8").splitlines()
           if line.startswith("ADE_val_")]
    if ids != [f"ADE_val_{number:08d}" for number in range(1, 2001)]:
        raise ValueError(f"Expected the complete ordered ADE20K validation split: {split}")
    pairs = [(sid, f"images/validation/{sid}.jpg", f"annotations/validation/{sid}.png")
             for sid in ids]
    build_index(config, pairs, split, args.overwrite)


if __name__ == "__main__":
    main()
