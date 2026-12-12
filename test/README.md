# 从一张图理解 data.py

希望从更短、无需参数的脚本逐步学习，请先看 [tutoring 第 1 课](tutoring/README.md)。下方的 `read_voc.py` 是包含预览、全量检查和报告生成的综合示例。

先打开已经生成的[原图 / GT / 叠加图](outputs/voc_sample/2007_000033_preview.png)，再读 [read_voc.py](read_voc.py)。

完整 1,449 张验证集已检查通过，失败 0 张；本次生成的 [VOC20 类别统计报告](outputs/voc20_stats/voc20_report.md) 可以直接打开。

这张样本 `2007_000033` 的数据是：

| 内容 | 数组形状 | 一个位置 `(y, x)` 存什么 |
| --- | --- | --- |
| RGB 图片 | `(366, 500, 3)` | 三个颜色值，例如 `[171, 169, 170]` |
| GT 真值 | `(366, 500)` | 一个类别编号，例如 `1` 表示飞机 |

同一个坐标在两张数组中对应同一个位置：图片告诉你“看起来是什么颜色”，GT 告诉你“标注者认为它是什么”。本图 GT 只有 **0=背景、1=飞机、255=忽略**。彩色 GT 只是把编号涂上颜色方便观察，计算时使用的仍是整数编号。

## 按三步运行

在项目根目录执行，使用 `datasetProcess`；本示例只需要 NumPy 和 Pillow。

```bash
conda activate datasetProcess
cd /home/lei/projects/projOVSSReAndEva

# 第一步：读一张图片与 GT，打印形状/类别/像素对应关系，生成对照图。
python test/read_voc.py --mode sample

# 第二步：检查完整验证集，输出 validation.json。
python test/read_voc.py --mode check

# 第三步：重新完整检查，通过后生成 VOC20 类别统计报告。
python test/read_voc.py --mode stats
```

`sample` 可以加 `--sample-id 2007_000042` 换图。输出默认存到 `test/outputs/` 下新建的带时间戳目录；终端会显示路径。也可用 `--output <新目录>` 指定位置，已有目录不覆盖。

`stats` 已包含完整检查，不必先运行 `check`；三个模式是供你分步学习的入口。`check/stats` 检查固定的全部 1,449 张，不支持抽样后声称完成全量统计。

## data.py 到底做了什么

脚本开头将 `calculate/` 加入导入路径，然后直接使用这些接口：

| 调用 | 通俗理解 | 此时是否已经读图 |
| --- | --- | --- |
| `load_config(...)` | 读规则：数据放哪里、有哪些类别、哪些编号忽略 | 没有 |
| `load_index(config)` | 读名单：每条记录给出图片与对应 GT 的路径 | 没有 |
| `project_path(config['data_root'])` | 把配置中的数据根目录变成完整路径 | 没有 |
| `read_gt(config, row)` | 找到这张 GT，核对校验值，读取并转换标签编号 | 已读 GT |

`read_gt` 内部依次调用 **`read_label` → `map_gt_labels`**。VOC 编号本来就是 0–20，因此映射后类别含义保持不变；255 仍忽略。

最核心的代码是：

```python
# 以下是 read_voc.py 中已有导入环境下的核心调用。
config = load_config(PROJECT / "calculate/configs/voc2012.json")
row = load_index(config)[0]                       # 名单第一条，不是图片数组
image_path = project_path(config["data_root"]) / row["image"]
with Image.open(image_path) as image:
    rgb = np.array(image.convert("RGB"))         # Pillow 读取原图
gt = read_gt(config, row)                        # data.py 读取真值
```

**当前 `data.py` 不提供 RGB 图片读取接口**，所以示例用 Pillow 打开原图；算分只需要预测标签和 GT，平时 `eval.py` 无需打开 RGB。

## 全量检查与统计报告怎么看

- 检查名单：与官方 `Segmentation/val.txt` 的 1,449 条及顺序一致，划分校验值一致。
- 检查每张图：RGB 能完整解码；GT 文件校验值匹配、标签合法；RGB 与 GT 的宽高相同。
- 检查总量：`前景像素 + 背景像素 + ignore 像素 = 全部像素`。
- 有坏样本时，`validation.json` 记录失败 ID 和原因，脚本以失败状态退出，不生成类别统计报告。

通过后，`voc20_report.md` 方便直接阅读，`voc20_classes.csv` 方便用表格软件分析，`validation.json` 保存检查结果、配置、环境及文件校验值。

**VOC20 在这里指 20 个前景类别的 GT 分布，不是模型的 VOC20 mIoU。**背景 0 和 ignore 255 单列，现有 VOC21 评估配置不变。

“出现图片数”指多少张图片至少有一个该类像素，不是物体数量；一图可以有多类。“占有效像素”包含背景作为分母，“占前景像素”只以 20 类前景像素为分母，两者都排除 ignore。图像与 GT 均不缩放。

这些检查保证读取和统计的一致性，不代替人工判断标注是否语义正确。

## 是否用了 MMSegmentation

**本示例和 `data.py` 没有使用 MMSegmentation。**当前 `eval.py` 的日常评价使用项目自己的 `Evaluator`，依赖 NumPy、Pillow、SciPy。

只有显式运行 `calculate/metrics.py --compare-mmseg` 时，才会导入 MMSegmentation 的 `IoUMetric` 和 PyTorch，对照 mIoU 计算结果。这项对照此前已在 CorrCLIP 环境完成，`datasetProcess` 无需安装它们即可完成本页所有操作。
