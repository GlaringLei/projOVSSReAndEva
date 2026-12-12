"""Replay hash-verified historical eval.py runs and check the signed-ignore change.

python calculate/tests/regression_ignore.py --output calculate/runs/<new-directory>
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from calculate.data import load_config, load_index, project_path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def comparable(result):
    # Only timing and the declared ignore representation may change.
    result = json.loads(json.dumps(result))
    result.pop("evaluation_seconds", None)
    if "boundary" in result:
        result["boundary"].pop("ignore_index", None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "historical": [], "single_metrics": [], "self_checks": []}

    def run(name, config, extra):
        folder = output / name
        command = [sys.executable, str(PROJECT / "calculate/eval.py"), "--config", str(config),
                   "--output", str(folder), *extra]
        subprocess.run(command, cwd=PROJECT, check=True)
        return read(folder / "metrics.json")

    config_path = PROJECT / "calculate/configs/voc2012.json"
    config = load_config(config_path)
    rows = load_index(config)
    all_results = {}
    for level in [30, 50]:
        baseline = PROJECT / f"calculate/runs/PASCAL-VOC-2012-val21_model-evaluation_perturbation{level}"
        metadata = read(baseline / "config.json")
        selected = rows[:metadata["limit"]]
        assert [r["id"] for r in selected] == metadata["sample_ids"]
        assert sha(project_path(config["index"])) == metadata["index_sha256"]
        pred_dir = Path(metadata["prediction_directory"])
        for row in selected:
            assert sha(pred_dir / row["prediction"]) == metadata["prediction_sha256"][row["id"]]
        current = run(f"voc_perturbation{level}", config_path,
                      ["--pred-dir", str(pred_dir), "--limit", str(metadata["limit"]), "--metrics", "all"])
        previous = read(baseline / "metrics.json")
        assert comparable(current) == comparable(previous), f"Regression mismatch: {baseline}"
        assert current["boundary"]["ignore_index"] == -1
        report["historical"].append({"baseline": str(baseline.relative_to(PROJECT)),
                                     "baseline_metrics_sha256": sha(baseline / "metrics.json"),
                                     "input_hashes_matched": True, "all_counts_and_scores_exactly_equal": True,
                                     "summary": current["summary"]})
        all_results[level] = current

    for mode, keys in [("miou", ["aAcc", "mIoU", "mAcc"]),
                       ("boundary", ["mBoundaryIoU"]), ("bf", ["mBF@2px", "mBF@5px"])]:
        current = run(f"voc_single_{mode}", config_path,
                      ["--pred-dir", str(PROJECT / "calculate/runs/sim_voc_case7_perturbation30"),
                       "--limit", "5", "--metrics", mode])
        for key in keys:
            assert current["summary"][key] == all_results[30]["summary"][key]
        per_class_keys = {"miou": ["intersection", "union", "IoU", "Acc"],
                          "boundary": ["boundary_intersection", "boundary_union", "BoundaryIoU"],
                          "bf": ["BF@2px", "BF@5px"]}[mode]
        for left, right in zip(current["per_class"], all_results[30]["per_class"]):
            for key in per_class_keys:
                assert left[key] == right[key], (mode, key)
        report["single_metrics"].append({"mode": mode, "matches_all": True})

    for name in ["voc2012", "scannet25k", "pcontext59"]:
        current = run(f"{name}_selfcheck", PROJECT / f"calculate/configs/{name}.json",
                      ["--gt-as-prediction", "--limit", "3", "--metrics", "all", "--iou-backend", "compare"])
        assert all(value == 1.0 for value in current["summary"].values())
        assert current["boundary"]["ignore_index"] == -1
        report["self_checks"].append({"dataset": name, "images": current["images"],
                                       "all_available_scores_perfect": True, "iou_backend": "compare"})
    report["status"] = "passed"
    (output / "regression_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"Regression passed: {output / 'regression_report.json'}")


if __name__ == "__main__":
    main()
