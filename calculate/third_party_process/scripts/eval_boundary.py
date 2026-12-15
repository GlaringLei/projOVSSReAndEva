"""离线评估入口：读取 GT/预测 → 默认官方边界 IoU → 保存可追溯结果。

职责与输入输出
    复用 calculate/data.py 加载配置、固定名单和 GT，调用 BoundaryIoUEvaluator
    完成评价；不加载分割模型，不生成预测，不改变输入图片尺寸。
    GT 是数据集原始标签编号，按配置映射；预测是已统一的内部编号 0..C-1。
    支持单通道/调色板标签 PNG，不接受 RGB 可视化、logits 或概率图。
    输出新运行目录内的 config.json、run.log、metrics.json、per_class.csv；
    仅 --save-boundaries 时另存边界 .npy。拒绝覆盖已有输出目录。

命令行用法（在项目根目录激活 datasetProcess 后执行）
    python -m calculate.third_party_process.scripts.eval_boundary --gt-as-prediction --limit 1
        固定名单首图 GT 自评，检查非空类为 1，不是模型成绩。
    python -m calculate.third_party_process.scripts.eval_boundary --gt gt.png --pred pred.png
        直接评估一对文件，不读取固定名单；默认 VOC 配置。
    python -m calculate.third_party_process.scripts.eval_boundary --pred-dir predictions --limit 5
        按固定名单评估前 5 张，预测路径须匹配索引中的 prediction 字段。
    python -m calculate.third_party_process.scripts.eval_boundary --config calculate/configs/scannet25k.json --pred-dir predictions
        换为 ScanNet 配置；不传 --limit/--sample-id 就遍历全部固定名单。

关键参数
    --pred / --pred-dir / --gt-as-prediction 三选一；--pred 必须搭配 --gt。
    --sample-id 和 --limit 互斥，仅用于固定名单模式。
    --boundary-ratio 覆盖边界比例；--mean-class-ids 1 2 ... 指定均值类别。
    --iou-backend 默认 official；numpy 用历史备份计数，compare 显式核对两路。
    --output 指定新目录，否则存入 calculate/runs；相对路径按项目根目录解析。

内部接口（一般从命令行 main() 进入，需要调试时可逐层查看）
    parse_arguments() → 检查参数并解析绝对路径。
    select_samples(config, args) → (本次样本列表, 完整名单长度)。
    read_label_pair(config, row, args) → 内部编号的 (gt, prediction)。
    source_snapshot() → 官方版本、代码哈希和依赖版本，供对比复查。
    write_json(path, value) → 写标准 JSON，拒绝 NaN；空类别应使用 None。
    main() → 读取/逐图累计/汇总/保存，记录完成状态及失败原因。

适配新模型只需提供符合固定索引和内部编号的预测；适配新数据集先维护
    data.py 使用的配置、类别映射和索引。对比模型时应固定名单、类别均值范围、
    ratio、ignore 规则与尺寸处理；这些实际设置均写入运行记录。
"""
import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np

# 支持 python 文件路径 和 python -m 两种启动方式；库模块内部使用相对导入。
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from calculate.data import (is_masked_simulation, load_config, load_index, map_gt_labels, project_path,
                            read_gt, read_label, read_prediction, read_simulation_prediction, sha256)
from calculate.third_party_process.scripts.boundary_iou import BoundaryIoUEvaluator
from calculate.third_party_process.scripts.label_boundary import OFFICIAL_SOURCE
from calculate.third_party_process.scripts.official_boundary_iou import OFFICIAL_IOU_SOURCE


def parse_arguments():
    """检查输入模式，避免把直接文件和固定索引两种评估范围混在一起。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="calculate/configs/voc2012.json", help="数据集标签配置")
    parser.add_argument("--gt", help="单张原始 GT PNG；不传则使用固定验证集名单")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pred", help="与 --gt 配对的预测类别 PNG")
    source.add_argument("--pred-dir", help="固定验证集预测目录，文件名遵循索引")
    source.add_argument("--gt-as-prediction", action="store_true", help="GT 自评，不代表模型成绩")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--sample-id", help="固定名单中的一个样本 ID")
    scope.add_argument("--limit", type=int, help="固定名单前 N 张；不传范围参数即全量")
    parser.add_argument("--boundary-ratio", type=float, help="覆盖配置中的边界比例")
    parser.add_argument("--mean-class-ids", type=int, nargs="+", help="参与均值的内部类别 ID")
    parser.add_argument("--iou-backend", choices=("numpy", "official", "compare"), default="official",
                        help="默认 official：官方 RLE；numpy：历史备份计数；compare：两路对照")
    parser.add_argument("--save-boundaries", action="store_true", help="额外保存每张边界图为 .npy")
    parser.add_argument("--output", help="新结果目录，禁止覆盖已有目录")
    args = parser.parse_args()
    if args.pred and not args.gt:
        parser.error("--pred 必须与 --gt 一起使用")
    if args.gt and (args.pred_dir or args.sample_id or args.limit is not None):
        parser.error("--gt 单文件模式不能与 --pred-dir、--sample-id 或 --limit 混用")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于 0")
    # 后续函数只处理绝对路径，终端所在目录不会影响数据选择。
    for name in ("config", "gt", "pred", "pred_dir", "output"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, project_path(value).resolve())
    return args


def select_samples(config, args):
    """返回选定样本与完整名单长度。单文件模式无需验证集索引。"""
    if args.gt:
        return [{"id": args.gt.stem}], 1
    rows = load_index(config)
    total = len(rows)
    if args.sample_id:
        rows = [row for row in rows if row["id"] == args.sample_id]
        if not rows:
            raise ValueError(f"固定名单中不存在样本：{args.sample_id}")
    if args.limit is not None:
        if args.limit > total:
            raise ValueError(f"--limit={args.limit} 超过固定名单长度 {total}")
        rows = rows[:args.limit]
    return rows, total


def read_label_pair(config, row, args, *, simulation=False):
    """返回内部编号的 (GT, prediction)，保持原始文件不变。

    GT 复用原始编号映射；预测已经是内部编号，不做第二次映射。
    本入口不自动缩放，尺寸错误会直接报错，避免改变边界几何形状。
    """
    if args.gt:
        gt = map_gt_labels(config, read_label(args.gt))
    else:
        gt = read_gt(config, row)
    if args.gt_as_prediction:
        prediction = gt.copy()
    elif args.pred:
        prediction = read_label(args.pred)
    elif simulation:
        prediction = read_simulation_prediction(args.pred_dir, row, gt, config)
    else:
        prediction = read_prediction(args.pred_dir, row, gt.shape)
    return gt, prediction


def source_snapshot():
    """记录真正调用的官方文件与适配代码哈希，避免只记包名却无法复查算法。"""
    paths = [Path(__file__).parent / name for name in
             ("label_boundary.py", "boundary_iou.py", "boundary_iou_bak.py",
              "official_boundary_iou.py", "eval_boundary.py")]
    paths += [PROJECT_ROOT / "calculate/data.py", OFFICIAL_SOURCE, OFFICIAL_IOU_SOURCE]
    hashes = {str(path.relative_to(PROJECT_ROOT)): sha256(path.read_bytes()) for path in paths}
    try:
        commit = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT / "third_party/boundary-iou-api"), "rev-parse", "HEAD"],
            check=True, text=True, capture_output=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None  # 下载的源码若没有 .git，仍有文件哈希可追溯。
    packages = {}
    for name in ("numpy", "Pillow", "opencv-python", "pycocotools"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(code_sha256=hashes, official_commit=commit,
                python=platform.python_version(), packages=packages)


def write_json(path, value):
    """输出标准 JSON；拒绝 NaN，空类别必须明确写成 null。"""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def main():
    args = parse_arguments()
    config = load_config(args.config)
    rows, total = select_samples(config, args)
    ratio = args.boundary_ratio if args.boundary_ratio is not None else config["protocol"]["boundary_ratio"]
    mean_ids = args.mean_class_ids if args.mean_class_ids is not None else config.get("mean_class_ids")
    evaluator = BoundaryIoUEvaluator(config["classes"], boundary_ratio=ratio,
                                    ignore_index=config["ignore_index"], mean_class_ids=mean_ids,
                                    iou_backend=args.iou_backend)
    mode = "gt-self-check" if args.gt_as_prediction else "prediction-evaluation"
    simulation = is_masked_simulation(args.pred_dir, config)
    if simulation:
        mode = "simulation"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output or PROJECT_ROOT / "calculate/runs" / f"boundary_v2_{mode}_{stamp}"
    # 先准备来源记录；依赖/配置缺失时不留下一个看似有效的实验目录。
    metadata = dict(config=config, arguments={k: str(v) if isinstance(v, Path) else v
                                             for k, v in vars(args).items()},
                    mode=mode, input_mode="file-pair" if args.gt else "fixed-index",
                    indexed_samples=total, selected_samples=len(rows),
                    protocol=evaluator.result()["protocol"], adapter_version="V2",
                    boundary_ratio=ratio, mean_class_ids=evaluator.mean_class_ids, iou_backend=args.iou_backend,
                    ignore_rule="GT ignore is not a class; no neighborhood removal or prediction clipping",
                    command=sys.argv, output_directory=str(output), status="running", **source_snapshot())
    if args.gt:
        metadata["input_sha256"] = {str(args.gt): sha256(args.gt.read_bytes())}
        if args.pred:
            metadata["input_sha256"][str(args.pred)] = sha256(args.pred.read_bytes())
    else:
        metadata["index_sha256"] = sha256(project_path(config["index"]).read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "config.json", metadata)
    if args.save_boundaries:
        (output / "boundaries").mkdir()
    started = time.perf_counter()
    with (output / "run.log").open("w", encoding="utf-8") as log:
        def report(message):
            print(message, flush=True)
            log.write(message + "\n")
            log.flush()

        report(f"{mode}: {len(rows)}/{total} 张，协议={metadata['protocol']}，适配接口=V2，IoU={args.iou_backend}")
        try:
            for number, row in enumerate(rows, 1):
                gt, prediction = read_label_pair(config, row, args, simulation=simulation)
                maps = evaluator.update(prediction, gt, gt_as_prediction=args.gt_as_prediction,
                                        simulation=simulation)
                # 编号文件名不会与样本 ID 中的斜杠混淆；日志保留编号和样本对应关系。
                if args.save_boundaries:
                    for key in ("gt_boundary", "pred_boundary"):
                        np.save(output / "boundaries" / f"{number:06d}_{key}.npy", maps[key])
                line = f"{number}/{len(rows)} {row['id']} shape={gt.shape} width={maps['width_pixels']}px"
                if number == 1 or number % 100 == 0 or number == len(rows):
                    report(line)
                else:
                    log.write(line + "\n")
            result = evaluator.result()
            result["mode"] = mode
            for item in result["per_class"]:
                item["source_id"] = config["source_label_ids"][item["id"]]
            write_json(output / "metrics.json", result)
            with (output / "per_class.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(result["per_class"][0]))
                writer.writeheader()
                writer.writerows(result["per_class"])
            metadata["status"] = "complete"
            report(f"mBoundaryIoU={result['summary']['mBoundaryIoU']}，"
                   f"参与均值的类别={result['evaluated_classes']}/{len(evaluator.mean_class_ids)}")
            if args.iou_backend == "compare":
                report(f"官方 mBoundaryIoU={result['summary']['mBoundaryIoU_official']}，"
                       f"两路对照={result['comparison']}")
            report(f"结果目录：{output}")
        except Exception as error:
            metadata["status"] = "failed"
            metadata["error"] = str(error)
            report(f"FAILED: {error}")
            log.write(traceback.format_exc())
            raise
        finally:
            metadata["processed_samples"] = evaluator.images
            metadata["elapsed_seconds"] = time.perf_counter() - started
            write_json(output / "config.json", metadata)


if __name__ == "__main__":
    main()
