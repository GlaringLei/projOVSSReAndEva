"""Dataset-level semantic metrics. See README.md for the frozen v1 protocol."""
# 指标层：只接收已对齐的 H×W 类别编号数组，不读取真实数据集或加载模型。
# 正常使用：创建 Evaluator → 对每张图调用 update → 最后调用 result。
# 全部指标先按类别跨图累计计数，再算逐类得分和类别平均，不平均逐图分数。
# 本文件后半部分是人工标签自检，以及可选的 MMSegmentation 对照。
import argparse
import unittest

import numpy as np
from scipy import ndimage


def boundary(mask, width):
    """Inner square-erosion band; outside the image is background."""
    # mask 为某一类别的布尔区域。腐蚀可理解为从该区域边缘向内收缩 width 层。
    # 对布尔数组做方形最小值滤波，等价于用 3×3 方形结构元腐蚀 width 次。
    # 原区域减去收缩后的内部，得到内边界带；图像外补 0，因此图像边缘也算边界。
    eroded = ndimage.minimum_filter(mask, size=2 * width + 1, mode="constant", cval=0)
    return mask & ~eroded


def safe_region(valid, width):
    # valid 表示 GT 可评价的像素。仅保留方形邻域中没有 ignore 像素的位置，
    # 防止未标注区域周围人为出现边界，影响边界指标。
    # 与 boundary 的补 0 不同，这里图像外补 1，避免把图像边缘误当成 ignore。
    # Exclude ignored pixels and their neighborhood, but retain image borders.
    return ndimage.minimum_filter(valid, size=2 * width + 1, mode="constant", cval=1)


def divide(num, den):
    # 安全计算逐类比值。分母为 0 时保留 NaN，表示该类没有可评价的统计量；
    # 不直接设成 0 或 1，以免不存在的类别拉低或抬高宏平均。
    return np.divide(num, den, out=np.full(np.shape(num), np.nan, dtype=float), where=den > 0)


class Evaluator:
    # 为一次评估保存累计状态；多个模型或多个数据集应分别创建实例。
    # num_classes 决定有效内部 ID 的范围 0..C-1；ignore_index 只由 GT 决定。
    def __init__(self, num_classes, ignore_index=255, boundary_ratio=0.02,
                 bf_tolerances=(2, 5), with_boundary=True):
        # 先检查协议参数，避免非法带宽、容差或与真实类别重叠的 ignore 编号。
        if num_classes < 1 or ignore_index in range(num_classes):
            raise ValueError("invalid class count/ignore index")
        if not np.isfinite(boundary_ratio) or boundary_ratio <= 0:
            raise ValueError("boundary_ratio must be positive and finite")
        if not bf_tolerances or any(t < 1 or int(t) != t for t in bf_tolerances):
            raise ValueError("BF tolerances must be positive integer pixels")
        self.n = num_classes
        self.ignore = ignore_index
        self.ratio = boundary_ratio
        self.tolerances = tuple(bf_tolerances)
        self.with_boundary = with_boundary

        # 三组累计量：
        # confusion[真值类别, 预测类别]：像素数量，供 mIoU 使用。
        # bi / bu：各类边界带的交集/并集像素数，供 Boundary IoU 使用。
        # bf[t][类别]：容差 t 下的 [预测轮廓数, GT轮廓数, 命中预测数, 命中GT数]。
        # 使用 int64 跨图累加，避免普通小整数类型容量不足。
        self.confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.bi = np.zeros(num_classes, dtype=np.int64)
        self.bu = np.zeros(num_classes, dtype=np.int64)
        # Per class: prediction count, GT count, matched prediction, matched GT.
        self.bf = {t: np.zeros((num_classes, 4), dtype=np.int64) for t in self.tolerances}
        self.images = 0

    def update(self, prediction, target):
        # 输入是一对等大的整数标签图；此处不做缩放、argmax 或原始标签映射。
        # 那些工作必须在进入指标层之前完成，才能让不同模型按相同规则算分。
        pred, gt = np.asarray(prediction), np.asarray(target)
        if pred.shape != gt.shape or gt.ndim != 2 or not gt.size:
            raise ValueError(f"expected nonempty equal HxW labels: pred={pred.shape}, GT={gt.shape}")
        if pred.dtype.kind not in "uib" or gt.dtype.kind not in "uib":
            raise ValueError("labels must be integers")
        valid = gt != self.ignore
        # 忽略范围只看 GT。有效 GT 上的非法预测必须报错，不能让模型用 255
        # 回避困难像素。GT 本身为 ignore 的位置则不贡献任何像素统计。
        for name, values in (("GT", gt[valid]), ("prediction", pred[valid])):
            if np.any((values < 0) | (values >= self.n)):
                raise ValueError(f"{name} IDs must be 0..{self.n - 1} at valid GT pixels")
        gt_valid, pred_valid = gt[valid].astype(np.int64), pred[valid].astype(np.int64)
        # 将每对 (GT类别g, 预测类别p) 编成 g*C+p，使用 bincount 一次统计，
        # 再还原成 C×C 矩阵。例如 C=3 时，编码 5 对应 GT=1、预测=2。
        # 对角线是预测正确的像素，其他位置表示某个真值类别被错分到另一类。
        self.confusion += np.bincount(self.n * gt_valid + pred_valid,
                                      minlength=self.n ** 2).reshape(self.n, self.n)
        self.images += 1
        # 全 ignore 的图仍记入处理张数，但不贡献有效像素或边界统计。
        if not self.with_boundary or not valid.any():
            return
        width = max(1, int(round(self.ratio * np.hypot(*gt.shape))))
        # Boundary IoU 带宽按原图对角线的比例计算（默认 2%，至少 1px）。
        # 只在距 ignore 足够远的位置比较边界带。
        bi_valid = safe_region(valid, width)
        # Common support for BF@2/BF@5: no ignore pixel within max(t)+1.
        bf_valid = safe_region(valid, max(self.tolerances) + 1)
        # BF@2 和 BF@5 共用安全区域：默认排除 ignore 的 6px 方形邻域。
        # 其中额外 1px 对应轮廓提取厚度，使两档容差在同一支持区域上比较。
        for c in np.union1d(gt_valid, pred_valid):
            # 只遍历本图在 GT 或预测中出现的类别，既避免空算，也保留误检类。
            g, p = (gt == c) & valid, (pred == c) & valid

            # A. Boundary IoU：分别提取同类边界带，累加它们的交集和并集。
            gb, pb = boundary(g, width) & bi_valid, boundary(p, width) & bi_valid
            self.bi[c] += np.count_nonzero(gb & pb)
            self.bu[c] += np.count_nonzero(gb | pb)

            # B. BF-score：提取 1px 内轮廓，然后判断对方的同类轮廓是否足够近。
            # ng 是 GT 轮廓像素数，npred 是预测轮廓像素数。
            gc, pc = boundary(g, 1) & bf_valid, boundary(p, 1) & bf_valid
            ng, npred = np.count_nonzero(gc), np.count_nonzero(pc)
            # 距离变换给出每个位置到最近轮廓像素的欧氏距离。
            # ~gc 使 GT 轮廓处为 0，于是 dg 在预测轮廓上的值就是到 GT 的距离；
            # dp 同理。任一侧为空时没有可匹配轮廓，命中数应为 0。
            # Empty contours have no matches; avoid EDT's implicit outside feature.
            dg = ndimage.distance_transform_edt(~gc) if ng and npred else None
            dp = ndimage.distance_transform_edt(~pc) if ng and npred else None
            for t in self.tolerances:
                # mp 用于 precision（预测轮廓有多少靠近 GT），mg 用于 recall
                # （GT 轮廓有多少被预测覆盖）。两者不能用一个交集计数替代。
                # 这是邻近匹配，允许多个像素命中同一个邻居，不做一对一配对。
                mp = np.count_nonzero(pc & (dg <= t)) if dg is not None else 0
                mg = np.count_nonzero(gc & (dp <= t)) if dp is not None else 0
                self.bf[t][c] += (npred, ng, mp, mg)

    def result(self, classes):
        # 将当前累计量转换成可保存的结果，不清空状态、不再读取图片。
        # classes 按内部 ID 顺序提供名称，只用于结果标注。
        if len(classes) != self.n:
            raise ValueError("class names do not match num_classes")
        intersection = np.diag(self.confusion)
        # 每类交集 = 对角线 TP；并集 = 预测该类的总数 + GT该类的总数 - TP。
        # confusion 的列和对应预测数量，行和对应 GT 数量。
        union = self.confusion.sum(0) + self.confusion.sum(1) - intersection
        values = {"IoU": divide(intersection, union)}
        if self.with_boundary:
            values["BoundaryIoU"] = divide(self.bi, self.bu)
            for t, counts in self.bf.items():
                # 先用跨图累计的命中数计算 P、R，再算 F1=2PR/(P+R)。
                # 一侧轮廓为空、另一侧非空时得 0；两侧在全集都为空时记 NaN。
                npred, ng, mp, mg = counts.T
                precision = np.divide(mp, npred, out=np.zeros(self.n), where=npred > 0)
                recall = np.divide(mg, ng, out=np.zeros(self.n), where=ng > 0)
                score = np.divide(2 * precision * recall, precision + recall,
                                  out=np.zeros(self.n), where=(precision + recall) > 0)
                score[(npred + ng) == 0] = np.nan
                values[f"BF@{t}px"] = score

        def scalar(value):
            # NumPy 标量转普通 float；不可评价值转 None，方便合法 JSON 序列化。
            return float(value) if np.isfinite(value) else None

        # 各类等权做宏平均，仅跳过没有可评价统计量的 NaN 类别。
        # 若一个指标所有类都不可评价，汇总值也为 None，不伪造一个分数。
        summary = {("mIoU" if k == "IoU" else "m" + k):
                   scalar(np.nanmean(v)) if np.isfinite(v).any() else None
                   for k, v in values.items()}
        per_class = [dict(id=c, name=name, gt_pixels=int(self.confusion[c].sum()),
                          **{k: scalar(v[c]) for k, v in values.items()})
                     for c, name in enumerate(classes)]
        # 保存 0..1 的原始分数、逐类结果与混淆矩阵，便于复查统计来源。
        return dict(images=self.images, valid_pixels=int(self.confusion.sum()),
                    scale="0..1; null means no evaluable support", summary=summary,
                    per_class=per_class, confusion_matrix=self.confusion.tolist())


class MetricEvaluator:
    """核心指标编排：区域 IoU、Boundary IoU V2 和原有 BF 分别累计。

    与数据 IO 解耦。official/compare 均以官方区域指标作为主结果。
    legacy 仅切换区域 IoU；Boundary IoU 始终复用第三方适配器的官方后端。
    """
    def __init__(self, classes, ignore_index=255, boundary_ratio=0.02,
                 bf_tolerances=(2, 5), with_boundary=True, iou_backend="official",
                 gt_as_prediction=False, with_region=True, with_bf=None, simulation=False):
        if iou_backend not in ("official", "compare", "legacy"):
            raise ValueError("unsupported IoU backend")
        self.classes = list(classes)
        # None 保留旧调用约定；总入口显式指定三个开关，分别选择指标。
        self.with_region = with_region
        self.with_bf = with_boundary if with_bf is None else with_bf
        if not (with_region or with_boundary or self.with_bf):
            raise ValueError("at least one metric must be enabled")
        self.gt_as_prediction = gt_as_prediction
        self.simulation = simulation
        self.boundary = None
        if with_boundary:
            from calculate.third_party_process.scripts.boundary_iou import BoundaryIoUEvaluator
            self.boundary = BoundaryIoUEvaluator(
                classes, ignore_index=ignore_index, boundary_ratio=boundary_ratio,
                iou_backend="official")
        self.legacy = (Evaluator(len(classes), ignore_index, boundary_ratio,
                                 bf_tolerances, self.with_bf)
                       if self.with_bf or (with_region and iou_backend == "legacy") else None)
        self.region = None
        if with_region and iou_backend != "legacy":
            from calculate.third_party_process.scripts.IoU_eval import IoUEvaluation
            self.region = IoUEvaluation(classes, ignore_index, backend=iou_backend)

    def update(self, prediction, target):
        # 原样传递标签：V2 不裁剪 GT ignore 上的预测，不删除 ignore 邻域。
        # 自评模式必须显式传入，不能根据 pred == gt 自动猜测。
        if self.boundary is not None:
            self.boundary.update(prediction, target, gt_as_prediction=self.gt_as_prediction,
                                 simulation=self.simulation)
        if self.region is not None:
            self.region.update(prediction, target)
        if self.legacy is not None:
            self.legacy.update(prediction, target)

    def result(self, classes):
        if list(classes) != self.classes:
            raise ValueError("class names mismatch")
        if self.region is not None:
            result = self.region.result()
        elif self.legacy is not None:
            result = self.legacy.result(classes)
        else:
            result = dict(images=self.boundary.images, summary={},
                          scale="0..1; null means no evaluable support",
                          per_class=[dict(id=c, name=name) for c, name in enumerate(classes)])
        if self.region is not None and self.legacy is not None:
            legacy = self.legacy.result(classes)
            result["confusion_matrix"] = legacy["confusion_matrix"]
            result["summary"].update({k: v for k, v in legacy["summary"].items() if k != "mIoU"})
            for row, previous in zip(result["per_class"], legacy["per_class"]):
                row.update({k: v for k, v in previous.items() if k not in row})
        # 旧 Evaluator 附带的分数只作内部统计，输出严格遵循所选指标。
        result["summary"].pop("mBoundaryIoU", None)
        for row in result["per_class"]:
            row.pop("BoundaryIoU", None)
        if not self.with_region:
            result["summary"].pop("mIoU", None)
            for row in result["per_class"]:
                row.pop("IoU", None)
        if self.with_bf:
            result["bf_protocol"] = "ovss-semantic-v1"
        if self.boundary is not None:
            # 旧 Evaluator 为 BF 仍计算旧边界计数；这里只发布 V2 的 BoundaryIoU。
            # 完整 V2 输出单独保留；平铺表的交并计数加前缀，避免覆盖区域计数。
            boundary = self.boundary.result()
            result["boundary"] = boundary
            result["boundary_protocol"] = boundary["protocol"]

            result["summary"]["mBoundaryIoU"] = boundary["summary"]["mBoundaryIoU"]
            for row, boundary_row in zip(result["per_class"], boundary["per_class"]):
                row.update(BoundaryIoU=boundary_row["BoundaryIoU"],
                           boundary_intersection=boundary_row["intersection"],
                           boundary_union=boundary_row["union"],
                           boundary_included_in_mean=boundary_row["included_in_mean"])
        return result


class MetricChecks(unittest.TestCase):
    # 小型人工案例用于检查算法，不依赖真实数据集图片，也不生成验证数据文件。
    # 只有词表映射测试读取两个数据集配置，其余测试只操作内存数组。
    def test_dataset_label_vocabularies(self):
        # 完整枚举 ScanNet 原始 0..40：仅 0 被忽略，1..40 必须逐项保留。
        # 同时确认 VOC 的背景 0 保留，磁盘 ignore=255 统一为内部 -1。
        from data import PROJECT, load_config, map_gt_labels
        scan = load_config(PROJECT / "calculate/configs/scannet25k.json")
        raw = np.arange(41, dtype=np.uint8).reshape(1, 41)
        expected = np.array([[-1, *range(40)]], dtype=np.int32)
        np.testing.assert_array_equal(map_gt_labels(scan, raw), expected)
        self.assertEqual(scan["classes"][21], "ceiling")
        self.assertEqual(scan["classes"][37:], ["otherstructure", "otherfurniture", "otherprop"])
        self.assertEqual(scan["text_classes"][23], "refrigerator")
        with self.assertRaises(ValueError):
            map_gt_labels(scan, np.array([[41]], dtype=np.uint8))
        voc = load_config(PROJECT / "calculate/configs/voc2012.json")
        raw = np.array([[*range(21), 255]], dtype=np.uint8)
        np.testing.assert_array_equal(map_gt_labels(voc, raw),
                                      np.array([[*range(21), -1]], dtype=np.int32))

    def test_manual_iou_and_absent_class(self):
        # 两个出现的类别各有 TP=1、并集=3，因此 mIoU 应为 1/3。
        # 第三个类别完全缺席，应该为 None，而不是作为 0 拉低平均值。
        e = Evaluator(3, with_boundary=False)
        e.update(np.array([[0, 1], [0, 1]]), np.array([[0, 0], [1, 1]]))
        r = e.result(["a", "b", "absent"])
        self.assertAlmostEqual(r["summary"]["mIoU"], 1 / 3)
        self.assertIsNone(r["per_class"][2]["IoU"])

    def test_perfect_and_ignore(self):
        # 所有有效像素预测正确；只在 GT ignore 区域写非法值，分数仍应为 1。
        gt = np.zeros((40, 40), dtype=np.uint8)
        gt[10:30, 10:30] = 1
        gt[:, :3] = 255
        pred = gt.copy()
        pred[:, :3] = 42  # Ignored GT must never improve/degrade any metric.
        e = Evaluator(3)
        e.update(pred, gt)
        for value in e.result(["a", "b", "absent"])["summary"].values():
            self.assertEqual(value, 1.0)

    def test_boundary_tolerance_and_missing_object(self):
        # 两条竖线相距 3px：2px 容差匹配不到，5px 容差应全部匹配。
        # 再令预测完全漏掉目标，验证目标类的分割/边界分数均为 0。
        gt = np.zeros((40, 40), dtype=np.uint8)
        pred = gt.copy()
        gt[10:25, 10] = 1
        pred[10:25, 13] = 1
        e = Evaluator(2)
        e.update(pred, gt)
        c = e.result(["bg", "object"])["per_class"][1]
        self.assertEqual(c["BoundaryIoU"], 0.0)
        self.assertEqual(c["BF@2px"], 0.0)
        self.assertEqual(c["BF@5px"], 1.0)
        e = Evaluator(2)
        e.update(np.zeros_like(gt), gt)
        c = e.result(["bg", "object"])["per_class"][1]
        for name in ("IoU", "BoundaryIoU", "BF@2px", "BF@5px"):
            self.assertEqual(c[name], 0.0)

    def test_all_ignored_and_rejected_input(self):
        # 全 ignore 输入没有可评价内容，返回 None；非法预测 ID 或尺寸不等报错。
        e = Evaluator(2)
        e.update(np.zeros((4, 4), dtype=int), np.full((4, 4), 255))
        self.assertTrue(all(v is None for v in e.result(["a", "b"])["summary"].values()))
        with self.assertRaises(ValueError):
            e.update(np.full((4, 4), 2), np.zeros((4, 4), dtype=int))
        with self.assertRaises(ValueError):
            e.update(np.zeros((3, 4), dtype=int), np.zeros((4, 4), dtype=int))

    def test_dataset_accumulation(self):
        # 第一张只有 1 个正确像素，第二张有 9 个错误像素。
        # 全集类别0 IoU=1/10，类别1 IoU=0，mIoU=0.05；不能平均两张图的成绩。
        e = Evaluator(2, with_boundary=False)
        e.update(np.array([[0]]), np.array([[0]]))
        e.update(np.zeros((3, 3), dtype=int), np.ones((3, 3), dtype=int))
        self.assertAlmostEqual(e.result(["a", "b"])["summary"]["mIoU"], 0.05)


def compare_mmseg():
    """Optional reference check; MMSeg is not a runtime dependency."""
    # 仅显式使用 --compare-mmseg 时才导入 PyTorch/MMSeg，不影响轻量环境日常使用。
    # 固定随机种子生成 7 对标签，包含 ignore 像素，比较全数据累计后的逐类 IoU。
    import torch
    from mmseg.evaluation.metrics import IoUMetric
    rng = np.random.default_rng(2026)
    e = Evaluator(4, with_boundary=False)
    intersection, union = np.zeros(4), np.zeros(4)
    for _ in range(7):
        gt = rng.integers(0, 4, size=(31, 47), dtype=np.int64)
        pred = rng.integers(0, 4, size=gt.shape, dtype=np.int64)
        gt[rng.random(gt.shape) < 0.2] = 255
        e.update(pred, gt)
        i, u, _, _ = IoUMetric.intersect_and_union(torch.from_numpy(pred), torch.from_numpy(gt), 4, 255)
        intersection += i.numpy()
        union += u.numpy()
    actual = [c["IoU"] for c in e.result(list("abcd"))["per_class"]]
    # 对照的是具体逐类数值，而不只是最终平均值，以免不同误差恰好相互抵消。
    np.testing.assert_allclose(actual, intersection / union, rtol=0, atol=1e-12)
    print("MMSegmentation IoUMetric comparison passed (7 images, ignore pixels included).")


if __name__ == "__main__":
    # 两个独立调试入口：--self-check 跑人工案例；--compare-mmseg 跑第三方对照。
    # 自检失败时返回非零退出码，便于终端或后续自动化流程识别失败。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--compare-mmseg", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MetricChecks))
        if not result.wasSuccessful():
            raise SystemExit(1)
    if args.compare_mmseg:
        compare_mmseg()
    if not (args.self_check or args.compare_mmseg):
        parser.print_help()
