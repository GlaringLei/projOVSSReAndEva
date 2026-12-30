"""为 COCO-Stuff 171 和 COCO-Object 81 建立独立的 val2017 评估索引。"""
import argparse
import json
from pathlib import Path
import re
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from calculate.data import build_index, load_config, project_path, sha256

SPLIT = Path(__file__).resolve().with_name("val2017.txt")
CONFIGS = [PROJECT / "calculate/configs" / name
           for name in ("coco_stuff171.json", "coco_object81.json")]


def prepare(config, ids, overwrite):
    # DINOde 将类别表和 masks/val 放在同一基准目录中。类别表下标就是 PNG 编号。
    vocab = config["label_vocabulary"]
    source = Path(vocab["source"])
    blob = (project_path(config["data_root"]) / source).read_bytes()
    if sha256(blob) != vocab["sha256"] or json.loads(blob) != config["classes"]:
        raise ValueError(f"COCO class names differ from the configured vocabulary: {source}")
    if config["source_label_ids"] != list(range(len(config["classes"]))):
        raise ValueError(f"Expected DINOde PNG IDs in class order: {source}")

    masks = source.parent / "masks/val"
    pairs = [(sid, f"raw/val2017/{sid}.jpg", (masks / f"{sid}.png").as_posix())
             for sid in ids]
    build_index(config, pairs, SPLIT, overwrite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="指定单个 COCO 配置，默认生成两套索引")
    parser.add_argument("--overwrite", action="store_true", help="允许替换已有且内容发生变化的索引")
    args = parser.parse_args()

    # 与两个 DINOde val.npy 中的 image_id 顺序一致。保留前导零和纯背景图。
    ids = SPLIT.read_text(encoding="ascii").splitlines()
    if (len(ids) != 5000 or ids != sorted(set(ids))
            or any(not re.fullmatch(r"[0-9]{12}", sid) for sid in ids)):
        raise ValueError(f"Expected 5,000 ordered, unique 12-digit COCO IDs: {SPLIT}")
    configs = [args.config] if args.config else CONFIGS
    for path in configs:
        prepare(load_config(path), ids, args.overwrite)


if __name__ == "__main__":
    main()
