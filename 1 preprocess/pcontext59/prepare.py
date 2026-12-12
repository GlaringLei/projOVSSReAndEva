"""Freeze the prepared PC-59 validation split; leave original PNGs unchanged."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from calculate.data import build_index, load_config, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "calculate/configs/pcontext59.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    root = project_path(config["data_root"])
    split = root / "val.txt"
    ids = split.read_text().split()
    pairs = [(sid, f"JPEGImages/{sid}.jpg", f"Labels_59/{sid}.png") for sid in ids]
    build_index(config, pairs, split, args.overwrite)


if __name__ == "__main__":
    main()
