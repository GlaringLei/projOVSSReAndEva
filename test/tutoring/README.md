# 分步学习项目工具

按以下顺序逐步学习。每个脚本都有中文步骤注释，直接使用项目现有实现；MMSegmentation 教程后续再增加。

| 课次 | 脚本 | 学习目标 |
| --- | --- | --- |
| 1 | [01_data_read_one.py](01_data_read_one.py) | 调用 data.py，读取一张 RGB 和 GT |
| 2 | [02_metrics_by_hand.py](02_metrics_by_hand.py) | 用能手算的标签理解四项指标及跨图累计 |
| 3 | [03_metrics_one_voc.py](03_metrics_one_voc.py) | 单张真实 VOC GT：比较正确与故意出错的预测 |
| 4 | [04_metrics_many_voc.py](04_metrics_many_voc.py) | 前 N 张与全量评估，支持读取真实预测 |

第 1 课说明见下文；第 2–4 课的公式、命令和断点指引见 [metrics 分步教程](metrics_guide.md)。eval.py 的简明用途及参数见 [统一入口说明](../../calculate/README.md#evalpy-做了什么)。

## 第 1 课：读取一张 VOC 图片及其 GT

脚本：[01_data_read_one.py](01_data_read_one.py)。只有一个 `main()`，从上往下执行，无需启动参数，也不生成文件。

```bash
conda activate datasetProcess
cd /home/lei/projects/projOVSSReAndEva
python test/tutoring/01_data_read_one.py
```

脚本按七步打印结果：

| 步骤 | 代码中的对象 | 你需要理解的内容 |
| --- | --- | --- |
| 1. 读配置 | `config`，字典 | 数据在哪里，有哪些类别 |
| 2. 读索引并选一条 | `rows`，列表；`row`，字典 | 名单中的记录只保存路径等信息，不是图片像素 |
| 3. 拼完整路径 | `image_path`、`gt_path` | 根据数据根目录找到实际文件 |
| 4. 读 RGB | `rgb`，三维数组 | 每个像素有三个颜色值 |
| 5. 读 GT | `gt`，二维数组 | 每个像素有一个类别编号 |
| 6. 查看同一坐标 | `rgb[y, x]`、`gt[y, x]` | 一边是颜色，一边是对应的语义类别 |
| 7. 统计当前图标签 | `labels`、`counts` | 每种编号出现了多少次，即占多少像素 |

本课调用的 `data.py` 接口：

```text
load_config(配置文件路径) → 配置字典
load_index(配置字典) → 样本记录列表
project_path(配置中的路径) → 完整路径
read_gt(配置字典, 一条样本记录) → GT 整数数组
```

`read_gt` 内部会调用 `read_label` 和 `map_gt_labels`；本课先用外层接口，打断点时再进入它们。RGB 原图通过 Pillow 读取，MMSegmentation 和模型推理不参与这节课。

## 先看哪些变量

默认取第一条记录，即 `2007_000033`。预期读到：

```text
名单长度：1449
rgb.shape：(366, 500, 3)
gt.shape： (366, 500)
labels：  [0, 1, 255]
counts：  [143868, 30937, 8195]
```

其中 `0=背景`、`1=飞机`、`255=忽略`。计数之和为 `366 × 500 = 183000`。`rows[0]` 的 0 表示“名单第一条”，`gt` 中的 0 表示“背景”，它们不是同一个概念。

想看图片，可打开此前生成的[原图 / GT / 叠加图](../outputs/voc_sample/2007_000033_preview.png)。先结合图观察数组含义，再尝试把 `row = rows[0]` 改成 `rows[1]` 读取下一张图；换图后形状和标签数量可能不同。

## 建议的断点顺序

确认 VS Code 选择 `datasetProcess`，打开本课脚本，通过右上角的“调试 Python 文件”启动即可。

1. 在 `[2]` 对应的 `print` 行暂停：展开 `rows` 和 `row`，观察名单与一条记录的区别。
2. 在 `gt = read_gt(config, row)` 行暂停：此时 `rgb` 已读好，按 F11 进入 `data.py`。
3. 在 `[5]` 对应的 `print` 行暂停：此时 GT 已读好，查看 `rgb.shape`、`gt.shape`。
4. 在 `[7]` 对应的 `print` 行暂停：查看 `labels`、`counts`；用 `np.count_nonzero(gt == 1)` 验证飞机像素数。

断点停在一行时，该行尚未执行。若按 F5 选择已有的固定 `launch.json` 配置，需将其中的 `program` 指向本课文件，或选择运行 `${file}` 的配置并留空参数。

读完这一课，应能解释：**配置是规则，索引是名单，RGB 是颜色，GT 是类别；data.py 将路径和原始标签整理成后续可以统一使用的数据。**
