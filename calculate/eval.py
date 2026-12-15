"""离线评估总调度：选择指标评估模块，委托执行并保存结果。"""
# pathlib 和 sys 都是 Python 标准库；from ... import ... 导入指定名称，
# import sys 则导入整个模块，之后通过 sys.path 访问其属性。
from pathlib import Path
import sys

# __file__ 是当前脚本的路径；resolve() 得到解析符号链接后的绝对路径。
# parents 从 0 开始：parents[0] 是 calculate/，parents[1] 是项目根目录。
# PROJECT_ROOT 大写表示约定上的常量，Python 本身并不禁止重新赋值。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# sys.path 是 Python 搜索模块的路径列表。直接执行 python calculate/eval.py
# 时，首个搜索目录通常是 calculate/，因此补入它的上一级以便导入 calculate。
# str() 将 Path 对象转为字符串；not in 避免重复插入；insert(0, ...) 放在最前。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 以下都是项目内模块：点号分隔包/子包/模块，导入后通过名称调用函数或类。
# evaluation_run 提供参数解析和共用运行流程；MetricEvaluator 组合多项指标；
# IoU_eval 在此仅提供区域指标源码/依赖版本快照，评估统一由 MetricEvaluator 调度。
from calculate.evaluation_run import parse_arguments, run_evaluation
from calculate.metrics import MetricEvaluator
from calculate.third_party_process.scripts import IoU_eval


def main(argv=None):
    # def 定义函数；argv=None 表示调用者可省略参数。
    # None 交给 argparse 后会读取 sys.argv[1:]（终端参数，不含脚本名）；
    # 也可传字符串列表，如 main(["--gt-as-prediction", "--metrics", "miou"])。
    # `parse_arguments(argv)` 跑完解析 + 校验，得到完整的 `args`（是 `argparse.Namespace` 对象），用 args.metrics 这种属性语法取值。
    # 注意：--iou-backend 会转换为属性 args.iou_backend（连字符变为下划线）。
    args = parse_arguments(argv)
    # 四种模式都走同一个工厂与运行流程，只改变指标开关。
    # 每行含义相同：选择该单项，或选择 all 时启用；in 是成员判断。
    with_region = args.metrics in ("miou", "all")       # 区域 IoU / mIoU
    with_boundary = args.metrics in ("boundary", "all")  # V2 Boundary IoU
    with_bf = args.metrics in ("bf", "all")             # BF@2px / BF@5px

    # 嵌套 def 定义一个“评估器工厂”：
    # 此刻只创建函数对象，不执行函数体；run_evaluation 读完配置后才调用它。
    def create_evaluator(config, *, simulation=False):
        # config 是从 JSON 读取的字典；[] 按键取值，键不存在会抛出 KeyError。
        # protocol 本身也是字典，保存边界带宽比例、BF 匹配容差等评价规则。
        protocol = config["protocol"]
        # 调用类名 MetricEvaluator(...) 会创建实例并执行其 __init__。
        # 前四项为位置参数，依次是类别名称列表、忽略编号、边界比例、BF 容差；
        # 后续为关键字参数，分别选择指标、区域后端与 GT 自评模式。
        # args 来自外层 main，属于闭包引用：工厂只接收 config，也能读取它。
        # with_boundary 控制官方 V2 Boundary IoU；with_bf 控制本地 BF。
        # with_region 控制区域指标；iou_backend 只选择区域指标实现。
        return MetricEvaluator(config["classes"], config["ignore_index"],
                               protocol["boundary_ratio"], protocol["bf_tolerances"],
                               with_boundary=with_boundary, iou_backend=args.iou_backend,
                               gt_as_prediction=args.gt_as_prediction, simulation=simulation,
                               with_region=with_region, with_bf=with_bf)

    def boundary_source_snapshot():
        # 仅复用独立入口的来源记录函数，不调用其参数解析、读图和保存流程。
        from calculate.third_party_process.scripts.eval_boundary import source_snapshot
        return source_snapshot()

    # Python 的函数也可作为参数：这里传 create_evaluator（无括号），而不是
    # 立即执行 create_evaluator(...)。共享流程内部用 evaluator_factory(config)
    # 得到实例，再逐图 update(pred, gt)，最后 result(classes) 汇总并保存文件。
    # source_snapshot= 是关键字传参；lambda: 表达式 定义无参数匿名函数。
    # 它在共享流程调用 source_snapshot() 时才生成来源快照，不是现在就生成。
    # 括号内可自然换行，无需反斜杠；return 把最终结果字典交给 main 的调用者。
    return run_evaluation(args, create_evaluator,
                          source_snapshot=(lambda: IoU_eval.source_snapshot(args.iou_backend)) if with_region else None,
                          boundary_source_snapshot=boundary_source_snapshot if with_boundary else None)


# 直接执行脚本（或 python -m calculate.eval）时，__name__ 是 "__main__"；
# import calculate.eval 时它是模块名，因此导入不会自动启动评估。
# 导入仍会执行上方的路径设置与 import；这里的保护仅控制 main() 是否调用。
if __name__ == "__main__":
    # 命令行入口忽略返回字典；打印日志、写结果文件由共享运行流程完成。
    main()
