"""V2 语义边界评估包：数据集/模型共用的 Boundary IoU 适配组件。

本文件只标识 Python 包，不运行计算、不重导出函数，也不读写文件。
使用时明确导入下列子模块，避免混淆完整区域与已提取的边界带：
    label_boundary.py：检查类别图，调用官方算法提取各类边界带。
    official_boundary_iou.py：已有边界带 → 官方 RLE IoU、交集、并集。
    boundary_iou.py：业务统一入口，默认官方路径，负责跨图累计和类别均值。
    eval_boundary.py：离线命令行入口，读取配置/标签/索引并保存评价结果。
    boundary_iou_bak.py：切换前的历史实现，仅用于回退与显式 NumPy 对照。

推荐 Python 用法（gt/pred 是相同尺寸的内部类别标签数组）：
    from calculate.third_party_process.scripts.boundary_iou import BoundaryIoUEvaluator
    evaluator = BoundaryIoUEvaluator(["background", "target"])
    evaluator.update(pred, gt)
    result = evaluator.result()  # 包含 summary 和 per_class，分数为 0..1。

命令行自评：
    python -m calculate.third_party_process.scripts.eval_boundary --gt-as-prediction --limit 1
    该命令会保存运行结果；仅需内存调试时使用 tests 下的示例或上述 Python 接口。
依赖沿用 datasetProcess 环境中的 NumPy/Pillow/OpenCV/pycocotools，无需 MMSeg。
"""
