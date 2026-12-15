"""共享离线运行设施：参数、data.py 读取循环、运行记录与文件保存。

不选择指标、不导入 eval.py 或具体指标模块。调用者注入 evaluator_factory(config)
及可选来源快照函数；评估器须实现 update(pred, gt) 与 result(classes)。
"""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import shlex
import sys
import time


from calculate.data import (PROJECT, is_masked_simulation, load_config, load_index, project_path,
                            read_gt, read_prediction, read_simulation_prediction, sha256)


def parse_arguments(argv=None, *, metric_choices=("all", "miou", "boundary", "bf"), default_metric="all"):
    # 1. 解析运行选项。(用 `argparse.ArgumentParser` 构建命令行解析器，返回解析完成的 `args` 命名空间对象)
    # 预测来源必须二选一：--pred-dir（真实预测）或 --gt-as-prediction（自评）。
    # 调试子集也只能选一种：指定一个样本，或取固定名单的前 N 个样本。
    parser = argparse.ArgumentParser(description=__doc__)
    # 1 命令行参数名，长选项，使用时写 `--config xxx`；解析完成后，属性名叫 `args.config`。
    # 2 告诉 argparse：把命令行传进来的字符串，自动转换成 `pathlib.Path` 对象。
    # 3 默认值：当命令行没有写 `--config` 的时候，`args.config` 就取这个默认路径；
    parser.add_argument("--config", type=Path, default=PROJECT / "calculate/configs/voc2012.json")
    # 互斥组 source（`required=True`）
    # `add_mutually_exclusive_group`：组内参数不能同时出现。
    # `required=True`：这个互斥组里必须恰好选一个；
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pred-dir", type=Path, help="PNG labels in contiguous evaluation IDs")
    source.add_argument("--gt-as-prediction", action="store_true", help="framework self-check ONLY; not a model score")
    # `add_mutually_exclusive_group()`，它是分组方法
    # 互斥组 selection（无 required）
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--sample-id", help="one index ID; ScanNet uses scene/frame")
    selection.add_argument("--limit", type=int, help="first N indexed samples for debugging")
    # `choices`：取值白名单，采用 argparse 原生校验，命令行给出的值必须落在给定序列里，否则直接报错；
    # 不传时使用 `default_metric`。
    # help：帮助文本，执行脚本加 `-h / --help` 时展示给用户看，说明这个参数用途，纯提示文字，不参与校验逻辑。
    parser.add_argument("--metrics", choices=metric_choices, default=default_metric,
                        help="all (default), region IoU/mIoU, Boundary IoU V2, or BF@2/5px")
    # `action="store_true"` 是 argparse 的规则：
    # - 命令行出现 `--resize-prediction` → `args.resize_prediction = True`；
    # - 命令行没有出现 → `args.resize_prediction = False`。
    parser.add_argument("--resize-prediction", action="store_true", help="explicit nearest-neighbor resize to GT")
    # 结果目录；可以给定输出目录，不传默认在 calculate/runs/ 下自动创建。
    parser.add_argument("--output", type=Path, help="new run directory; existing directories are never overwritten")
    parser.add_argument("--iou-backend", choices=("official", "compare", "legacy"), default="official",
                        help="REGION ONLY: official MMSeg (default), compare, or legacy; Boundary IoU stays official")
    # `argv` 是命令行参数列表，用来传给 `parse_arguments` 做解析。
    # 如果 argv 为 None，则`parse_args` 自动读取 `sys.argv[1:]`，也就是终端上敲的命令行参数；
    # 如果 argv 为 字符串列表：直接解析这份列表，不再读取终端。
    # 例如：`在eval.py的main(["--pred-dir", "xxx"])` → `argv` 是列表 → `parse_args` 解析这个列表。
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    return args


def run_evaluation(args, evaluator_factory, source_snapshot=None, boundary_source_snapshot=None):
    # 2. 读取配置和固定索引，按需缩小本次调试范围。
    # total 始终保留全集大小，便于在结果中区分“评估了几张”和“全集有几张”。
    # 指定的样本不在名单中就报错，避免打错 ID 后产生空结果。
    config = load_config(args.config)
    rows = load_index(config)
    total = len(rows)
    if args.sample_id:
        rows = [row for row in rows if row["id"] == args.sample_id]
        if not rows:
            raise ValueError(f"sample ID is not in the fixed validation index: {args.sample_id}")
    if args.limit:
        if args.limit > total:
            raise ValueError("--limit exceeds fixed validation index length")
        rows = rows[:args.limit]

    # 3. 创建本次专用结果目录，名称包含数据集、自评/模型评价类型和 UTC 时间。
    # exist_ok=False 会拒绝覆盖已有运行，保留旧实验的配置和成绩。
    mode = "gt-self-check" if args.gt_as_prediction else "model-evaluation"
    simulation = is_masked_simulation(args.pred_dir, config)
    if simulation:
        mode = "simulation"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or PROJECT / "calculate/runs" / f"{config['dataset']}_{mode}_{stamp}"

    # 4. 根据固定协议初始化累计器。此时没有分数，只有各类的计数容器。
    # --metrics miou 关闭边界计算，适合先检查读图和标签映射是否正确。
    protocol = config["protocol"]
    if protocol["version"] != "ovss-semantic-v1":
        raise ValueError("unsupported metric protocol version")
    evaluator = evaluator_factory(config, simulation=True) if simulation else evaluator_factory(config)

    # 5. 保存“运行时设置快照”。后续即使改了 configs/ 中的文件，仍能查到
    # 本次使用的配置、子集、预测目录、命令、依赖版本以及索引/代码校验值。
    # 不复制输入；记录预测文件校验值便于复核。
    metadata = dict(config=config, mode=mode, subset=bool(args.sample_id or args.limit),
                    indexed_samples=total, selected_samples=len(rows), sample_id=args.sample_id,
                    limit=args.limit, metrics=args.metrics, resize_prediction=args.resize_prediction,
                    prediction_directory=str(args.pred_dir.resolve()) if args.pred_dir else None,
                    index_sha256=sha256(project_path(config["index"]).read_bytes()),
                    code_sha256={name: sha256((Path(__file__).parent / name).read_bytes())
                                 for name in ("eval.py", "data.py", "metrics.py", "evaluation_run.py")},
                    command=shlex.join([sys.executable, *sys.argv]), python=platform.python_version(),
                    packages={p: importlib.metadata.version(p) for p in ("numpy", "Pillow", "scipy")})
    metadata.update(iou_backend=args.iou_backend, sample_ids=[row["id"] for row in rows], status="running")
    if source_snapshot is not None:
        metadata["iou_source"] = source_snapshot()
    if boundary_source_snapshot is not None:
        metadata["boundary_source"] = boundary_source_snapshot()
        metadata["boundary_protocol"] = "semantic-boundary-classmask-v1"
        metadata["boundary_iou_backend"] = "official"
    if args.metrics in ("all", "bf"):
        metadata["bf_protocol"] = "ovss-semantic-v1"
    if args.pred_dir:
        metadata["prediction_sha256"] = {
            row["id"]: sha256((args.pred_dir / row["prediction"]).read_bytes()) for row in rows}
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")

    # 6. 逐张评价；计时包括标签读取、映射、指标计算等，不代表模型推理速度。
    started = time.perf_counter()
    with (output / "run.log").open("w", encoding="utf-8") as log:
        def report(message):
            # 同一条信息同时写到终端和日志，并及时刷新，方便长任务中途查看。
            print(message, flush=True)
            log.write(message + "\n")
            log.flush()
        report(f"{mode}: {len(rows)}/{total} samples, metrics={args.metrics}")
        for number, row in enumerate(rows, 1):
            try:
                # GT 先转为内部类别编号；预测也必须使用同一套编号。
                # update 只累计本图对全数据集的贡献，不在这里平均各图分数。
                gt = read_gt(config, row)
                if args.gt_as_prediction:
                    pred = gt.copy()
                elif simulation:
                    pred = read_simulation_prediction(args.pred_dir, row, gt, config)
                else:
                    pred = read_prediction(args.pred_dir, row, gt.shape, args.resize_prediction)
                evaluator.update(pred, gt)
            except Exception as exc:
                # 记录出错样本后继续抛出异常，保留 traceback 供调试。
                # 不跳过坏样本，确保成功的全量运行确实覆盖固定名单。
                metadata.update(status="failed", error=str(exc), failed_sample=row["id"])
                (output / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
                report(f"FAILED sample={row['id']} GT={row['gt']}: {exc}")
                raise
            if number == 1 or number % 100 == 0 or number == len(rows):
                report(f"{number}/{len(rows)} last={row['id']} elapsed={time.perf_counter()-started:.1f}s")
        # 7. 全部样本处理完成后，统一计算逐类分数及宏平均。
        # 在统计结果旁补上原始 ID 和文本词汇，便于核对 ScanNet 的双向对应关系。
        result = evaluator.result(config["classes"])
        for row in result["per_class"]:
            row["source_id"] = config["source_label_ids"][row["id"]]
            if "text_classes" in config:
                row["text_class"] = config["text_classes"][row["id"]]
        result.update(mode=mode, subset=metadata["subset"], dataset=config["dataset"],
                      protocol=protocol, index_sha256=metadata["index_sha256"],
                      evaluation_seconds=time.perf_counter() - started)
        if args.metrics in ("all", "miou"):
            result["region_protocol"] = "semantic-iou-mmseg-v1" if args.iou_backend != "legacy" else "ovss-semantic-v1"
        # 8. JSON 保存完整结果（含混淆矩阵）；CSV 便于逐类查看和横向比较。
        # 不可评价的类别由 metrics.py 转为 None，写入 JSON 是 null，而不是 NaN。
        (output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        with (output / "per_class.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result["per_class"][0]))
            writer.writeheader()
            writer.writerows(result["per_class"])
        report(json.dumps(result["summary"], ensure_ascii=False))
        metadata.update(status="complete", processed_samples=len(rows))
        (output / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
        report(f"Saved: {output}")

    return result
