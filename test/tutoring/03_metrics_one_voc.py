"""第 3 课：读取一张真实 VOC GT，比较正确预测和故意出错的教学预测。无需参数。"""
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "calculate"))
from data import load_config, load_index, read_gt
from metrics import Evaluator


def main():
    # 第 1 步：复用第一课的 data.py 接口，读取固定名单中的第一张 GT。
    # 算分只需要预测和 GT，不需要再打开 RGB 图片。
    config = load_config(PROJECT_ROOT / "calculate/configs/voc2012.json")
    row = load_index(config)[0]
    gt = read_gt(config, row)
    print("[1] 样本：", row["id"], "；GT 形状：", gt.shape)

    # 第 2 步：没有模型预测时，自己构造两种情况观察分数变化。
    # copy 避免后面的修改污染 gt；标签都已经是本项目的内部类别编号。
    perfect_pred = gt.copy()
    wrong_pred = gt.copy()
    foreground = (gt != config["ignore_index"]) & (gt > 0)
    left_half = np.arange(gt.shape[1])[None, :] < gt.shape[1] // 2
    wrong_pred[foreground & left_half] = 0  # 左半图中的前景被故意漏成背景。
    print("[2] 故意改错的像素数：", np.count_nonzero(wrong_pred != gt))
    print("    这是用 GT 构造的教学预测，不是任何模型的实验成绩。")

    # 第 3 步：每种预测单独建一个 Evaluator，防止两组结果被累计到一起。
    # 协议参数直接读取项目配置，不在教程里另设一套边界规则。
    protocol = config["protocol"]
    for title, pred in [("正确预测（GT 自评）", perfect_pred), ("故意漏掉部分前景", wrong_pred)]:
        evaluator = Evaluator(
            num_classes=len(config["classes"]), ignore_index=config["ignore_index"],
            boundary_ratio=protocol["boundary_ratio"], bf_tolerances=protocol["bf_tolerances"])
        evaluator.update(pred, gt)  # 单张评估只调用一次 update。
        result = evaluator.result(config["classes"])

        # 第 4 步：summary 是类别平均分，per_class 是每个类别的分数。
        # 首图只出现背景和飞机，因此只打印参与像素评价的类别，其他类 IoU 为 None。
        # 注意：首图飞机轮廓在当前 ignore 邻域规则下被全部剔除，正确预测时它的
        # 边界指标为 None；这表示没有可评价轮廓，不是边界分数为 0 或程序没运行。
        # 此时总体边界均值只来自有边界支持的类别；用第 2 课无 ignore 的细线看容差。
        print(f"[3–4] {title}：")
        print("    总体指标：", result["summary"])
        for class_result in result["per_class"]:
            if class_result["IoU"] is not None:
                print("    逐类指标：", class_result)

    # 接入真实预测时，将上面的 pred 改为以下读取方式即可：
    # from data import read_prediction
    # pred = read_prediction('/你的预测目录', row, gt.shape)
    # 然后新建 Evaluator → update(pred, gt) → result(config['classes'])。


if __name__ == "__main__":
    main()
