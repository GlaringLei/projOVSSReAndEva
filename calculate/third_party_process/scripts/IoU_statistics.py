"""区域指标：MMSegmentation 官方计数 → 跨图累计 → IoU/mIoU、Acc/mAcc/aAcc。

只接收已映射、同尺寸 H×W 整数标签，不读取文件、不缩放、不运行模型。
IoUEvaluator(classes, ignore_index=255, compare=False).update(prediction, target)
result() 返回 0–1 原始精度结果；双空类别为 None，不参加宏平均。
compare=True 独立调用旧 metrics.Evaluator，逐图及累计核对计数和分数。
"""
import importlib.metadata
import inspect
from pathlib import Path

import numpy as np


def _official():
    # 延迟导入：仅使用旧指标或 BoundaryIoU 时不要求安装 MMSeg/PyTorch。
    from mmseg.evaluation.metrics import IoUMetric
    import torch
    return IoUMetric, torch


def source_snapshot():
    """记录实际执行的官方源码及版本，不下载或修改第三方源码。"""
    from calculate.data import sha256
    metric, _ = _official()
    source = Path(inspect.getfile(metric))
    packages = {}
    for name in ('mmsegmentation', 'mmengine', 'mmcv', 'mmcv-lite', 'torch', 'numpy'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return dict(backend='MMSegmentation IoUMetric', packages=packages,
                source=str(source), source_sha256=sha256(source.read_bytes()),
                adapter_sha256=sha256(Path(__file__).read_bytes()),
                accumulation='float64; official per-image histograms in chunks <= 2**20 pixels',
                score_scale='0..1, unrounded; nan_to_num=None')


def scalar(value):
    return float(value) if np.isfinite(value) else None

# IoUEvaluator 就是 official /compare 模式下真正负责统计、校验、计算 mIoU 的核心类
class IoUEvaluator:
    """流式 O(C) 累计；compare 模式额外保存旧实现的 O(C²) 混淆矩阵。"""
    def __init__(self, classes, ignore_index=255, compare=False):
        self.classes = list(classes)
        self.n = len(self.classes)
        if not self.n or ignore_index in range(self.n):
            raise ValueError('invalid classes/ignore_index')
        self.ignore_index = ignore_index
        self.metric, self.torch = _official()
        # self.totals：`shape=(4, 类别数)`，用 float64 累加，
        # 存放每一类的`intersection、union、pred_pixels、gt_pixels`；
        self.totals = self.torch.zeros((4, self.n), dtype=self.torch.float64)
        self.images = 0
        self.reference = None
        if compare:
            from calculate.metrics import Evaluator
            self.reference = Evaluator(self.n, ignore_index, with_boundary=False)

    def update(self, prediction, target):
        pred, gt = np.asarray(prediction), np.asarray(target)
        if pred.shape != gt.shape or gt.ndim != 2 or not gt.size:
            raise ValueError('expected nonempty equal HxW labels')
        if pred.dtype.kind not in 'uib' or gt.dtype.kind not in 'uib':
            raise ValueError('labels must be integers')
        valid = gt != self.ignore_index
        for name, values in (('GT', gt[valid]), ('prediction', pred[valid])):
            if np.any((values < 0) | (values >= self.n)):
                raise ValueError(f'{name} IDs must be 0..{self.n - 1} at valid GT pixels')
        # 官方 histc 输出 float32。分块保证单块整数计数精确，再用 float64
        # 跨块/跨图累计，避免完整 ScanNet 的像素总数超过 float32 整数精度。
        # 先屏蔽 ignore 上任意预测值，避免 uint64 等无效值转换时溢出。
        p = self.torch.from_numpy(np.where(valid, pred, 0).astype(np.int64).ravel())
        g = self.torch.from_numpy(gt.astype(np.int64).ravel())
        counts = self.torch.zeros_like(self.totals)
        # 分块计算交并，避免单块像素量过大导致浮点计数精度丢失
        for start in range(0, gt.size, 2**20):
            # 调用 mmseg 接口得到当前块每一类的交集、并集、预测像素、真值像素
            # intersect_and_union 返回：intersection, union, pred_area, target_area
            parts = self.metric.intersect_and_union(
                p[start:start + 2**20], g[start:start + 2**20], self.n, self.ignore_index)
            # 堆叠四类统计量，转为 float64 累加到本图临时计数，
            # 得到一张图里每一类交、并、预测像素、真值像素；
            counts += self.torch.stack(parts).double()
        if self.reference is not None:
            before = self.reference.confusion.copy()
            self.reference.update(pred, gt)
            cm = self.reference.confusion - before
            i = np.diag(cm)
            np.testing.assert_array_equal(counts.numpy(), np.stack(
                (i, cm.sum(0) + cm.sum(1) - i, cm.sum(0), cm.sum(1))))
        # 把当前图片的四类（交、并、预测像素、真值像素）统计量，叠加到全局总和上。
        # 其形状统一为(4, num_classes)
        self.totals += counts
        # 图片计数
        self.images += 1

    def result(self):
        values = self.metric.total_area_to_metrics(*self.totals, metrics=['mIoU'], nan_to_num=None)
        # 首先初始化 summary
        summary = {'aAcc': scalar(values['aAcc'])}
        # 遍历以下两个指标，并作为 key
        for key in ('IoU', 'Acc'):
            v = values[key]
            # `np.nanmean(v)` 对所有类别的 IoU、Acc 求均值 → mIoU、mAcc
            # `np.isfinite(v).any()`：判断数组里是否至少存在一个不是 NaN、不是无穷大的有效值；
            # 如果 v 不存在一个有效值，则summary当前key的值即为None
            summary['m' + key] = scalar(np.nanmean(v)) if np.isfinite(v).any() else None
        counts = self.totals.numpy()
        # 列表推导式，用来生成每一个类别的明细记录
        # for c, name in enumerate(self.classes)：循环遍历全部类别，一类生成一条字典
        rows = [dict(id=c, name=name,                       # 类别编号、类别名
                     intersection=int(counts[0, c]),        # 该类总交集像素（从 totals/counts 取出）
                     union=int(counts[1, c]),               # 该类总并集像素
                     pred_pixels=int(counts[2, c]),         # 预测为该类的像素总数
                     gt_pixels=int(counts[3, c]),           # 真值里该类的总像素
                     IoU=scalar(values['IoU'][c]),          # 当前类单独 IoU（从 mmseg 返回的 values 取）
                     Acc=scalar(values['Acc'][c]))          # 当前类单独 Acc（scalar(...)作用：把 tensor /numpy 数值转成普通 Python 数值，方便序列化写入 json。）
                     for c, name in enumerate(self.classes)]
        result = dict(images=self.images,                   # 一共处理了多少张图片（标量，update 累加计数）
                      valid_pixels=int(counts[3].sum()),    # 所有真值有效像素总和（剔除 ignore_index）
                      backend='mmseg',                      # 标记指标计算后端（用作结果展示，因此无需和启动参数保持一致）
                      protocol='semantic-iou-mmseg-v1',     # 协议标识，用来区分评估格式版本，方便解析
                      scale='0..1; null means no evaluable support', # 指标值域说明：IoU/Acc 范围 0～1；无有效样本时可为 null
                      summary=summary,                      # 汇总指标：aAcc、mIoU、mAcc
                      evaluated_classes=int(np.count_nonzero(counts[1] > 0)), # 有效评估类别数量：union > 0，也就是真值里确实出现过的类别
                      per_class=rows)                       # 逐类别明细列表，就是上段构造的每一类的字典列表
        if self.reference is not None:
            ref = self.reference.result(self.classes)
            cm = self.reference.confusion
            i = np.diag(cm)
            np.testing.assert_array_equal(counts, np.stack(
                (i, cm.sum(0) + cm.sum(1) - i, cm.sum(0), cm.sum(1))))
            old = np.array([r['IoU'] if r['IoU'] is not None else np.nan for r in ref['per_class']])
            np.testing.assert_allclose(values['IoU'], old, rtol=0, atol=1e-12, equal_nan=True)
            np.testing.assert_allclose(summary['mIoU'] if summary['mIoU'] is not None else np.nan,
                                       ref['summary']['mIoU'] if ref['summary']['mIoU'] is not None else np.nan,
                                       rtol=0, atol=1e-12, equal_nan=True)
            for row, previous in zip(rows, ref['per_class']):
                row['IoU_custom'] = previous['IoU']
                row['abs_difference'] = (abs(row['IoU'] - previous['IoU'])
                                         if row['IoU'] is not None else None)
            result['comparison'] = dict(passed=True, counts_equal=True, atol=1e-12,
                                        mIoU_custom=ref['summary']['mIoU'],
                                        max_abs_difference=max((r['abs_difference'] or 0 for r in rows), default=0))
        return result
