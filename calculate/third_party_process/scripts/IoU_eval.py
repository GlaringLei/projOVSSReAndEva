"""IoU 评估模块：由 eval.py 调用，也支持独立命令行运行。

IoUEvaluation 选择统计后端并提供统一 update/result 接口；evaluate(args)
执行一次区域指标任务。共用 evaluation_run.py 的读写设施，不调用总入口。

python calculate/third_party_process/scripts/IoU_eval.py \
    --pred-dir calculate/runs/sim_voc_case7_perturbation50 --limit 5 --iou-backend compare
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calculate.data import sha256
from calculate.evaluation_run import parse_arguments, run_evaluation
from calculate.third_party_process.scripts import IoU_statistics


class IoUEvaluation:
    """区域评估接口；只接收数组，统计细节委托 IoU_statistics。"""
    def __init__(self, classes, ignore_index=255, backend="official"):
        if backend not in ("official", "compare", "legacy"):
            raise ValueError("unsupported IoU backend")
        self.classes = list(classes)
        self.backend = backend
        # 根据传入的 `backend` 参数，切换底层用来统计 IoU 的实现。
        if backend == "legacy":
            from calculate.metrics import Evaluator
            self.statistics = Evaluator(len(classes), ignore_index, with_boundary=False)
        else:
            self.statistics = IoU_statistics.IoUEvaluator(
                classes, ignore_index, compare=backend == "compare")

    def update(self, prediction, target):
        self.statistics.update(prediction, target)

    def result(self, classes=None):
        if classes is not None and list(classes) != self.classes:
            raise ValueError("class names mismatch")
        if self.backend == "legacy":
            return self.statistics.result(self.classes)
        return self.statistics.result()


def source_snapshot(backend="official"):
    snapshot = (dict(backend="legacy metrics.Evaluator") if backend == "legacy"
                else IoU_statistics.source_snapshot())
    snapshot["evaluation_sha256"] = sha256(Path(__file__).read_bytes())
    return snapshot


def evaluate(args):
    """供总调度调用：评估选定样本，保存运行记录并返回区域指标结果。"""
    # 校验分支：这个评估模块只负责 `miou`；是模块内部业务校验。
    if args.metrics != "miou":
        raise ValueError("IoU_eval only evaluates region metrics")
    # 在 evaluate 里只是把 lambda 这个函数对象传进 run_evaluation，
    # 此时不会执行 lambda 函数（而且需要的形参也未准备好）
    # 进到 `run_evaluation`：`evaluator_factory` 就是刚才那个 lambda；
    # 这里才调用这个 lambda，并且把已经加载好、校验过的 `config` 传进去；
    return run_evaluation(
        args, lambda config, simulation=False: IoUEvaluation(
            config["classes"], config["ignore_index"], args.iou_backend),
        source_snapshot=lambda: source_snapshot(args.iou_backend))


def main(argv=None):
    args = parse_arguments(argv, metric_choices=("miou",), default_metric="miou")
    return evaluate(args)


if __name__ == "__main__":
    main()
