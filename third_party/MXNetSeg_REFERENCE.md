# MXNetSeg 数据层参考与迁移记录

核查日期：2026-12-11。来源：https://github.com/leoquantang/MXNetSeg

- 本地源码：`third_party/MXNetSeg/`（独立 Git 克隆，main 分支，depth=1）。
- 固定参考提交：`43cdb70f7dbf41eeb8fa033327e75835a6227c0e`，提交日期 2022-03-15。
- 本轮仅克隆并审读源码；未安装上游环境、执行转换或修改现有数据/评估器。
- 保留上游 LICENSE 和源码来源注释；迁移文件时同步记录来源文件和提交。

## 适用范围

MXNetSeg 是基于 MXNet/GluonCV 的语义分割模型、训练、推理与评估工具库。包含 FCN、PSPNet、DeepLab、DANet、SETR 等模型，训练组件、多尺度/翻转推理、预测着色、PA/mIoU/逐类 IoU 统计。它不是当前项目的 OVSS 离线指标框架；数据层没有 ScanNet 适配器，评估入口没有 BoundaryIoU/BF。

参考价值主要在三处：

| 入口 | 内容 | 本项目落点 |
| --- | --- | --- |
| [dataset/README.md](MXNetSeg/dataset/README.md) | 各数据集预期目录结构 | `0 datasets/` 保留原始布局，以配置定位根目录 |
| [mxnetseg/data/](MXNetSeg/mxnetseg/data/) | 划分、图像/标签配对、类别及原始编号映射 | `1 preprocess/<Dataset>/prepare.py` 与 `calculate/configs/` |
| [scripts/](MXNetSeg/scripts/) | NYUv2、VOC/SBD 离线转换 | 需要时添加独立转换入口，输出派生标签与转换记录 |

目录文档不是全部数据集的完整下载/转换工具，实际路径应以对应加载器为准。例如文档的 `VOC 2012` 与代码的 `VOC2012` 拼写不同。

## 重点数据集

以下编号描述针对本次克隆的源码及其预期输入格式，不适用于所有同名数据集发行版。

| 数据集 | 上游实现 | 配对与编号规则 | 迁移注意 |
| --- | --- | --- | --- |
| VOC2012 | [voc.py](MXNetSeg/mxnetseg/data/voc.py) | `JPEGImages`、`SegmentationClass`、`ImageSets/Segmentation/val.txt`；21 类；255→-1 | 本项目已有对应流程，继续使用 255 ignore。上游 split=train 实际读取 trainval.txt |
| ADE20K | [ade20k.py](MXNetSeg/mxnetseg/data/ade20k.py) | `images/validation/*.jpg` 对应 `annotations/validation/*.png`；150 类；1..150→0..149，0→-1 | 适合首先迁移；显式排序、缺标签报错，内部 ignore 使用项目配置 |
| Cityscapes | [cityscapes.py](MXNetSeg/mxnetseg/data/cityscapes.py) | `leftImg8bit/val/<city>` 对应 `gtFine/val/<city>`；后缀替换为 `gtFine_labelIds`；19 个原始 ID 映射为 0..18 | 先确认标签是 labelIds 还是 trainIds，避免二次映射 |
| Pascal Context | [pcontext.py](MXNetSeg/mxnetseg/data/pcontext.py) | `JPEGImages`、`Labels_59`、train/val.txt；Detail API 从 JSON 生成标签；存储 0..59，再减 1 忽略 0 | 固定为 59 类协议；不可当成含背景 60 类或更大词表协议 |
| NYUv2 | [nyuv2.py](MXNetSeg/mxnetseg/data/nyuv2.py) | `images`、`labels40`、train/val.txt；1..40→0..39，0→-1 | 可参考编号方法；NYUv2 与 ScanNet 是不同数据集，不能复用其划分 |
| COCOStuff | [cocostuff.py](MXNetSeg/mxnetseg/data/cocostuff.py) | imageLists/train.txt、test.txt；MAT 中的 S 字段；NUM_CLASS=182；标签减 1 | 必须核对目标数据版本、类别数及划分；不能直接等同于 171 类协议 |
| MSCOCO | [mscoco.py](MXNetSeg/mxnetseg/data/mscoco.py) | 从 instance JSON 生成 VOC 21 类语义掩码，筛选样本并缓存 | 是 VOC 预训练用子集处理，不是完整 COCO 语义评估协议 |

其他加载器包括 BDD、CamVid、Mapillary、SUNRGBD、SiftFlow、StanfordBackground、Aeroscapes、MHP、GATECH、WeizmannHorses、SBD、VOCAug、CityCoarse，见 [DataFactory 注册入口](MXNetSeg/mxnetseg/data/__init__.py)。

## 三类预处理要分开

1. **离线标注转换**：MAT/JSON 等转二维类别图。VOC 已是调色板索引图，不必为了读取类别编号再生成灰度副本；真正 RGB 颜色标注需要颜色到类别的映射，不能简单 convert('L')。
2. **数据协议与索引**：固定 split、image/gt 路径、有序类别、原始 ID、ignore；复用本项目 `build_index()` 和 `map_gt_labels()`。
3. **模型输入变换**：RGB 归一化、缩放、裁剪、翻转属于模型端；不能放进当前离线 GT/预测算分入口。

上游 Dataset 的 mode=train/val 分别调用 GluonCV 的 `_sync_transform` / `_val_sync_transform`；相关几何变换实现在外部依赖。mode=testval 分支直接做图像/标签转换，绕开这些同步几何变换。注意 CLI 的命名不同：[evaluator.py](MXNetSeg/mxnetseg/engine/evaluator.py) 将 CLI mode=val 对应到 Dataset mode=testval；CLI mode=testval 则只导出验证集预测。

本项目应在固定 GT 网格上评估，保持标签边界与像素容差口径；预测需要恢复尺寸、裁剪位置和填充。类别图缩放用最近邻，但它不能自动逆转裁剪。模型 RGB 归一化应跟随对应模型，不能把上游 ImageNet 均值/方差直接用于所有 OVSS 模型。

## 阅读源码时发现的具体限制

- **本地 MAT 核查补充**：`0 datasets/pcontext59/trainval/*.mat` 的 `LabelMap` 是 uint16 原始 Context 编号，`labels.txt` 定义 459 类。`pcontext.py` 的映射表覆盖的 59 类集合与其 `classes` 集合一致，但排序后的原始 ID 对应类别顺序与 `classes` 顺序不一致。例如原始 ID 9 在本地标签表中是 bag，经上游排序映射后成为评价 ID 1，而 `classes[1]` 写的是 bicycle。迁移必须显式按选定的评价类别顺序建立 source_label_ids，不能将这两份顺序直接组合。此前把上游 classes 直接视为映射后顺序的建议需要据此修正。
- 本地 VOC2010 的 `SegmentationClass` 是 VOC 20 前景类加背景的标注，只有 1,928 张；Context MAT 有 10,103 张，且提供不同的像素语义。不能从这些 VOC PNG 重编号得到 PC-59。MAT 输入需替换上游 Detail/JSON 读取路径，并将未选入 PC-59 的合法原始类别明确映射为 ignore；上游 `_class_to_index` 会对不在表内的原始 ID 断言失败。
- 上游大多使用 ignore=-1，本项目使用 255；只迁移映射语义，不照搬数值或 MXNet NDArray。预测已经映射为评价 ID 时不要再做 GT 映射。
- ADE20K/Cityscapes 的扫描没有显式排序，部分缺标签情况只打印并跳过。本项目应排序、检查完整性并固定索引，避免不同运行使用不同子集。
- COCOStuff 的 testval 分支赋值给 `mask`，函数末尾却返回 `target`；这是静态审读发现的变量不一致，迁移前需修正并验证，不能直接依赖该路径。
- Pascal Context 文件头给出 `59类mIoU × 59/60` 的特殊估算。它不能替代真正计算 60 类的交并统计，不迁移到统一评估器。
- [NYUv2/preprocess.py](MXNetSeg/scripts/NYUv2/preprocess.py) 用 append 模式写 split，重复运行可能拼接/重复名单；原始 labels 强转 uint8，如果标签编号超过 255 会丢失信息。迁移需检查原始范围、选合适 dtype、幂等写入并检查图像/GT 方向。40 类标签与原始多类别标签应分清。
- [PascalVOCAug/README.md](MXNetSeg/scripts/PascalVOCAug/README.md) 建议合并并覆盖同名文件。本项目若接入应生成独立派生目录，明确冲突优先级、记录来源，保持原始 GT 不变。
- 上游锁定 MXNet 1.7.0/CUDA 10.1、GluonCV 0.9.1、NumPy 1.16.6 等旧依赖；参考数据规则不需要安装整套 requirements。转换脚本的额外依赖按实际需要隔离安装。

这些结论来自源码审读，未运行上游训练、加载器或数据转换。

## 建议的逐步迁移

1. **先做 VOC 对照**：比对 val 样本 ID、路径及标签 unique 值，确认已有实现覆盖上游有效规则；无需重写现有流程。
2. **优先接入 ADE20K150 或 Cityscapes19**：各新增一个 prepare.py 与配置，调用现有 build_index；数据协议先核对目标 OVSS 实验定义。
3. **再接入需要标注转换的数据集**：Pascal Context、NYUv2、特定版本 COCOStuff。独立转换器保存来源、映射、输出 dtype/尺寸、样本数与校验值，然后生成固定索引。
4. **每次迁移的验收**：检查缺失/重复样本、图像与 GT 尺寸、标签范围、ignore、类别顺序和背景策略；映射前后抽样可视化；GT 自评验证非空有效类别，并用独立手工标签案例和真实预测小批量验证。GT 自评本身不能证明语义映射正确。
5. **指标层继续复用**：输出仍为现有 `id/image/gt/prediction/gt_sha256` 索引和配置；IoU、BoundaryIoU、BF 使用当前实现，不引入上游评估依赖。

当前 ScanNet val40 索引、VOC val21 索引、配置及指标实现均不需要因克隆本仓库而改变。新增目标数据集尚未执行迁移。
