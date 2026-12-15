"""Shared index/label IO. Paths in configs are relative to the project root."""
# 数据层：负责“找对文件、读对标签、统一编号”，不负责计算分数。
# 两个 prepare.py 使用 build_index 写名单；eval.py 使用 load_index/read_gt/
# read_prediction 读取名单和标签。所有接口都围绕同一份数据集配置工作。
# 路径约定：配置中的相对路径以项目根目录为基准；索引内的 image/gt 路径
# 以 data_root 为基准；prediction 路径以命令行 --pred-dir 为基准。
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
SIMULATION_FORMAT = "gt-ignore-mask-v1"


def sha256(blob):
    # 将文件字节转成内容校验值，用来识别 GT、配置引用的索引和代码是否变化。
    # 校验值不保存原文件内容；读取方仍需通过路径找到实际文件。
    return hashlib.sha256(blob).hexdigest()


def project_path(value):
    # 绝对路径直接使用，相对路径拼到固定项目根目录，不依赖工作目录。
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def load_config(path):
    # 读取配置并检查类别列表的结构，避免编号表与类别名称错位。
    # source_label_ids[i] 是原始标签编号；classes[i] 是内部类别 i 的名称。
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = config["source_label_ids"]
    if not ids or len(ids) != len(config["classes"]) or len(set(ids)) != len(ids):
        raise ValueError("classes and source_label_ids must be aligned and unique")
    if len(ids) > np.iinfo(np.int32).max:
        raise ValueError("evaluation IDs must fit int32")
    ignore = config["ignore_index"]
    if type(ignore) is not int or not np.iinfo(np.int32).min <= ignore <= np.iinfo(np.int32).max:
        raise ValueError("ignore_index must be an int32 integer")
    if config["ignore_index"] in range(len(ids)):
        raise ValueError("ignore_index overlaps evaluation classes")
    # 新配置显式区分磁盘 ignore 与内部 ignore；兼容旧配置未声明此字段的情况。
    if "source_ignore_ids" in config:
        source_ignore = config["source_ignore_ids"]
        allowed = config["allowed_source_ids"]
        if (any(type(value) is not int for value in [*ids, *source_ignore, *allowed])
                or len(set(source_ignore)) != len(source_ignore)
                or len(set(allowed)) != len(allowed)
                or set(ids) & set(source_ignore)
                or set(ids) | set(source_ignore) != set(allowed)):
            raise ValueError("source_label_ids and source_ignore_ids must partition allowed_source_ids")
    # 文本类别是后续模型推理使用的词汇，一类对应一个短语。
    # 这里仅检查数量和非空；不生成文本特征，也不判断短语的语义是否合适。
    if "text_classes" in config:
        if len(config["text_classes"]) != len(ids) or any(
                not isinstance(name, str) or not name.strip() for name in config["text_classes"]):
            raise ValueError("text_classes must contain one nonempty phrase per class, in ID order")
    return config


def build_index(config, pairs, split_path, overwrite=False):
    """Freeze ordered samples and GT bytes, without copying dataset contents."""
    # pairs 中每项为 (样本ID, 图片相对路径, 真值相对路径)，保留传入顺序。
    # split_path 用于记录官方划分文件的校验值；输出位置由 config['index'] 指定。
    root = project_path(config["data_root"])
    rows = []
    seen = set()
    for sample_id, image, gt in pairs:
        # 重复样本会影响权重，缺文件会导致不同实验实际评估不同子集，因此报错。
        if sample_id in seen:
            raise ValueError(f"duplicate sample ID: {sample_id}")
        seen.add(sample_id)
        if not (root / image).is_file():
            raise FileNotFoundError(root / image)
        blob = (root / gt).read_bytes()
        # GT 只读不写。把内容校验值记在名单中，日后评估时可发现标签被替换。
        # 样本 ID 允许含 scene/frame，因此 prediction 也可以包含子目录。
        rows.append(dict(id=sample_id, image=image, gt=gt,
                         prediction=sample_id + ".png", gt_sha256=sha256(blob)))
    if not rows:
        raise ValueError("empty validation split")
    # 索引头部记录格式版本、数据集、类别和划分来源，samples 保存逐图记录。
    # 这些信息让读取方能够拒绝“用 val40 配置误读 val20 索引”之类的情况。
    index = dict(schema_version=1, dataset=config["dataset"], split="val",
                 source_split_sha256=sha256(Path(split_path).read_bytes()),
                 source_label_ids=config["source_label_ids"],
                 classes=config["classes"], samples=rows)
    payload = (json.dumps(index, ensure_ascii=False, indent=2) + "\n").encode()
    target = project_path(config["index"])
    # 内容不变可以重复生成；内容变化必须显式授权 overwrite，避免无意换名单。
    if target.exists() and target.read_bytes() != payload and not overwrite:
        raise ValueError(f"index changed: {target}; review changes, then use --overwrite")
    target.parent.mkdir(parents=True, exist_ok=True)
    # 先把完整内容写到同目录临时文件，再替换目标，减少留下半份索引的风险。
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(target)
    print(f"{config['dataset']}: {len(rows)} samples -> {target}", flush=True)


def load_index(config):
    # 返回有序的样本记录列表，不重新扫描数据目录，也不从现有预测中取交集。
    # 固定名单决定评估范围，而不是由模型这次恰好输出了哪些图片来决定。
    path = project_path(config["index"])
    index = json.loads(path.read_text(encoding="utf-8"))
    if index["schema_version"] != 1 or index["split"] != "val":
        raise ValueError("unsupported index schema/split")
    for key in ("dataset", "classes", "source_label_ids"):
        if index[key] != config[key]:
            raise ValueError(f"index/config mismatch: {key}")
    rows = index["samples"]
    # `{row["id"] for row in rows}`：集合推导，把所有样本的 `id` 放进集合。集合会自动去重。
    # 这意味着如果rows（字典列表）为空或id去重后发现长度<原来的长度（即有重复的id）则抛出异常
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("empty index or duplicate sample IDs")
    return rows


def read_label(path, expected_hash=None):
    # 将 PNG 解码成 H×W 的整数数组。GT 调用时传入校验值，预测通常不传。
    blob = Path(path).read_bytes()
    if expected_hash is not None and sha256(blob) != expected_hash:
        raise ValueError(f"GT changed since index creation: {path}")
    with Image.open(io.BytesIO(blob)) as image:
        # VOC 的 P 模式 PNG 用调色板显示颜色，但像素索引才是类别编号。
        # 因此直接转数组，不能 convert('RGB')；彩色可视化图也不能当预测标签。
        array = np.array(image)  # Preserve palette indices; never convert GT to RGB.
    if array.ndim != 2 or array.dtype.kind not in "uib":
        raise ValueError(f"expected integer class-ID image, got {array.shape}/{array.dtype}: {path}")
    return array


def read_gt(config, row):
    # 第一步读原始标签并核对文件内容；第二步转成评估器的连续类别编号。
    # 返回新数组，转换只发生在内存里，不改写磁盘上的原始 GT。
    raw = read_label(project_path(config["data_root"]) / row["gt"], row["gt_sha256"])
    return map_gt_labels(config, raw)


def map_gt_labels(config, raw):
    """Preserve the configured source vocabulary; only change the numeric encoding."""
    # allowed_source_ids 是“原始文件中允许出现的编号”，包含合法的未标注编号。
    # source_label_ids 则是“参与评价的类别编号”，两者作用不同。
    allowed = config["allowed_source_ids"]
    unknown = np.setdiff1d(np.unique(raw), allowed)
    if unknown.size:
        raise ValueError(f"unexpected source labels {unknown.tolist()}")
    # 默认先设成忽略，再将参与评价的原始类别逐个映射到 0..C-1。
    # 当前配置统一 ignore=-1：VOC 原始255、ScanNet/PC59原始0均在此转换。
    # 有符号 int32 保留 -1 和 >=255 的有效类别；磁盘原始编码无需修改。
    mapped = np.full(raw.shape, config["ignore_index"], dtype=np.int32)
    for target, source in enumerate(config["source_label_ids"]):
        mapped[raw == source] = target
    return mapped


def simulation_png_ignore(num_classes):
    """模拟图单独保留一个无符号 PNG 编号，避免覆盖有效类别 255。"""
    if num_classes > 65535:
        raise ValueError("模拟 PNG 没有可用的 ignore 编号")
    return 255 if num_classes <= 255 else 65535


def is_masked_simulation(directory, config):
    """只有显式标记的新模拟目录允许还原 ignore，旧导出和普通预测按原规则读取。"""
    if not directory:
        return False
    path = Path(directory) / "simulation.json"
    if not path.is_file():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "simulation_format" not in manifest:
        return False
    if (manifest["simulation_format"] != SIMULATION_FORMAT
            or manifest.get("status") != "complete"
            or manifest.get("dataset") != config["dataset"]
            or manifest.get("index_sha256") != sha256(project_path(config["index"]).read_bytes())
            or manifest.get("png_ignore_id") != simulation_png_ignore(len(config["classes"]))):
        raise ValueError(f"模拟预测未完成或与配置、索引、编码不匹配：{path}")
    return True


def read_simulation_prediction(directory, row, gt, config):
    """按模拟协议解码，不允许通过额外的 ignore 隐藏有效区域的预测错误。"""
    pred = read_prediction(directory, row, gt.shape).astype(np.int32)
    count = len(config["classes"])
    ignored = pred == simulation_png_ignore(count)
    if not np.array_equal(ignored, gt == config["ignore_index"]):
        raise ValueError(f"{row['id']}: 模拟预测与 GT 的 ignore 位置不一致")
    if np.any(~ignored & ((pred < 0) | (pred >= count))):
        raise ValueError(f"{row['id']}: 模拟预测含无效类别编号")
    pred[ignored] = config["ignore_index"]
    return pred


def read_prediction(directory, row, shape, resize=False):
    # 根据索引中的预测文件名读取 PNG，返回与 GT 同尺寸的类别数组。
    # 预测必须已经采用内部连续编号；这里不自动猜测是否为原始 NYU40 编码。
    path = Path(directory) / row["prediction"]
    pred = read_label(path)
    if pred.shape != shape:
        # 默认拒绝尺寸不一致；显式开启 resize 时才做最近邻恢复。
        # 类别编号不是连续数值，不能用双线性插值混合出不存在的中间类别。
        # NumPy 的 shape 是 (高, 宽)，Pillow 的 resize 参数是 (宽, 高)。
        if not resize:
            raise ValueError(f"{row['id']}: prediction {pred.shape} != GT {shape}: {path}; "
                             "restore to GT size, or explicitly use --resize-prediction")
        pred = np.array(Image.fromarray(pred.astype(np.int32)).resize(
            (shape[1], shape[0]), resample=Image.Resampling.NEAREST))
    return pred
