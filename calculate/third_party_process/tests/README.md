# 边界 mask 验证与调试

## 三个脚本各负责什么

| 脚本 | 职责 |
| --- | --- |
| [debug_voc_boundary_masks.py](debug_voc_boundary_masks.py) | 复用 `data.py` 读取指定 VOC 样本，检查并显示 GT 类别区域、一像素轮廓和评价边界带；提供共用的样本读取函数，不计算预测指标。 |
| [simulate_boundary_predictions.py](simulate_boundary_predictions.py) | 从 GT 生成模拟预测，支持下表列出的全部基准，可按固定索引导出单帧、前 N 帧或全量。 |
| [debug_voc_boundary_iou.py](debug_voc_boundary_iou.py) | 串联读取和模拟预测，统一提取两侧边界；默认官方 RLE 统计，打印逐类分数，显示区域、边界和指标图；显式 compare 可核对历史 NumPy 实现。 |

**三者关系：第一个负责读取和看清 GT，第二个负责构造预测，第三个把两者接起来完成评估与结果展示。** 默认交互示例在内存中调试；模拟器显式指定 `--output` 时才保存标签。

## 模拟预测命令：选数据 → 选 case → 保存 → 正式评估

在项目根目录、`datasetProcess` 环境中执行。不带任何参数仍保留原来的 VOC 单帧 8 场景展示；带参数时默认 VOC 首帧、case 7，只生成不显示、不保存，`--show` 保存单帧预览并尝试弹窗，`--save-preview` 可只保存预览；`--output` 才保存可用于评价的预测标签。

| 参数 | 含义 |
| --- | --- |
| `--dataset` | `voc2012`、`voc2012voc20`（别名 `voc20`）、`scannet25k`、`pcontext59`、`pcontext60`、`coco_stuff171`、`coco_object81`、`ade20k_nb`、`cityscapes19` |
| `--index 1` | 单帧，固定名单序号从 0 开始 |
| `--sample-id 2007_000042` | 按精确样本 ID 选单帧；ScanNet 如 `scene0568_00/000000` |
| `--limit 3` | 小批量：固定名单前 3 帧 |
| `--all` | 全量固定验证集，逐帧生成，不加载训练集 |
| `--case-id 7` | 一次只生成一个场景，ID 见下表 |
| `--output calculate/runs/sim_voc_case7` | 新预测目录；已有目录拒绝覆盖，相对路径按项目根目录解析 |
| `--show` | 先保存 GT/预测彩色预览，再尝试弹窗；GUI 等待窗口关闭，无窗口后端保存后直接返回 |
| `--save-preview test/outputs/preview.png` | 保存单帧彩色预览到指定 PNG；单独使用时不弹窗，已有文件拒绝覆盖 |
| `--fill-class-id` | 可选，指定有效区域内的漏检、越界和 case 6 填充类。不会覆盖 GT ignore。 |

四种范围参数互斥；不指定范围时为序号 0。默认每帧自动选择目标和错类；`--target-class-id`、`--wrong-class-id` 可手动指定内部编号，手动目标必须在每个选中样本中存在。

| case ID | 名称 | 模拟内容 / 可调参数 |
| --- | --- | --- |
| 0 | `reference_prediction` | 复制映射后的 GT，保留 ignore |
| 1 | `small_shift` | 完整标签水平平移；`--small-shift 3` |
| 2 | `large_shift` | 完整标签水平平移；`--large-shift 12` |
| 3 | `partial_missing` | 丢掉目标部分区域；`--missing-fraction 0.5` |
| 4 | `target_missing` | 丢掉整个目标区域 |
| 5 | `wrong_class` | 目标区域改成另一类别 |
| 6 | `all_fill_class` | 全部有效像素预测为填充类别 |
| 7 | `random_perturbation` | 完整区域随机形变；`--perturbation-factor 30 --smooth-sigma 12 --random-seed 42` |

命令行默认扰动参数为 30/12/42。种子每帧重置为同一指定值，因此同一帧单独生成和放在批量里生成的结果一致。形变采用最近邻，类别编号不会被插值改变。

所有场景固定保留映射后 GT 的 ignore 掩码。预览中灰色为 `-1`。只有配置的 `classes` 中名为 `background` 的类会被当作有效背景。无背景协议下，类别 0 也可以作为模拟目标。

| 协议 | 评价 ID 0 | 磁盘 GT 中转成 ignore 的编号 |
| --- | --- | --- |
| VOC21 | background | 255 |
| VOC20 | aeroplane | 0、255 |
| PC-60 | background | 无 |
| PC-59 | aeroplane | 0 |
| ScanNet-25k | wall | 0 |
| COCO-Stuff 171 | person | 255 |
| COCO-Object 81 | background | 无 |
| ADE20K_nb | wall | 0 |
| Cityscapes19 | road | 255 |

以下命令可核对 VOC20 的参考预测及 5 张图的全部指标。⭐（2026/12/15）

```bash
python calculate/third_party_process/tests/simulate_boundary_predictions.py \
  --dataset voc2012voc20 --limit 5 --case-id 0 --output calculate/runs/sim_voc20_ref
python calculate/eval.py --config calculate/configs/voc2012-VOC20.json \
  --pred-dir calculate/runs/sim_voc20_ref --limit 5 --metrics all
```

```bash
# 1. 单帧查看，不保存：VOC 序号 1，随机形变。
python -B calculate/third_party_process/tests/simulate_boundary_predictions.py \
  --dataset voc2012 --index 1 --case-id 7 --show

# 2. 导出 VOC 前 3 帧的 case 7。
python -B calculate/third_party_process/tests/simulate_boundary_predictions.py \
  --dataset voc2012 --limit 3 --case-id 7 \
  --output calculate/runs/sim_voc_case7

# 3. 用正式评估入口读取刚才的预测，范围也用前 3 帧。
python -B calculate/third_party_process/scripts/eval_boundary.py \
  --config calculate/configs/voc2012.json \
  --pred-dir calculate/runs/sim_voc_case7 --limit 3

# 4. 导出 ScanNet 全验证集的 case 1；填充类别显式设为 wall=0。
python -B calculate/third_party_process/tests/simulate_boundary_predictions.py \
  --dataset scannet25k --all --case-id 1 --fill-class-id 0 \
  --output calculate/runs/sim_scannet_case1

# 5. 全量评估不传 --limit，也不需要 --all。
python -B calculate/third_party_process/scripts/eval_boundary.py \
  --config calculate/configs/scannet25k.json \
  --pred-dir calculate/runs/sim_scannet_case1
```

导出完成会打印可直接复制的评估命令：单帧自动对应 `--sample-id`，小批量对应 `--limit`，全量不加范围参数。不同 case 使用不同输出目录；生成前三帧后不能直接运行全量评估，因为其余预测尚未生成。

```text
你指定的预测目录/
├─ simulation.json          数据集/配置、case、扰动参数、样本清单、完成状态、评估命令
├─ 2007_000042.png          VOC 示例：实际文件名严格使用索引 prediction 字段
└─ scene0568_00/000000.png  ScanNet 示例：保留场景子目录（两种数据集分开导出）
```

模拟图使用单通道 PNG，保留内部类别编号。PNG 无法存储负数，当前五个协议用 255 表示模拟 ignore，类别数超过 255 时改用 16 位 PNG 的 65535。请将 `simulation.json` 和 PNG 保存在同一预测根目录。两个评估入口通过 `--pred-dir` 识别 `simulation_format=gt-ignore-mask-v1`，检查导出完成状态和索引哈希，读回时还原 `-1` 并检查 ignore 位置与 GT 完全相同。此时运行记录为 `mode=simulation`。旧版模拟目录和真实预测继续使用完整类别图规则。

命令行数据流：`parse_arguments()` → `load_config/load_index` → `select_samples()` → 每帧 `read_gt()` → `generate_prediction_cases(case_ids=[ID])` → `save_prediction_labels()`。生成器默认仍返回全部 8 个场景，现有 Python 调用不用修改。正式评价仍由 `eval_boundary.py` 完成。


### `--show` 停在 `plt.show()` 时怎么调试

`plt.show()` 在普通 GUI 脚本中会等待窗口关闭，调试器停在那里不代表标签生成仍在计算。当前流程先完成预测保存、写出 `simulation.json` 的 complete 状态及评估命令，再处理预览。`--show` 会先把预览保存到 `test/outputs/simulation_previews/<样本>_<时间>.png`，无窗口后端（如 Agg）直接返回；有 GUI 时明确提示等待窗口关闭。

如果只想检查图像，不需要弹窗：

```bash
python calculate/third_party_process/tests/simulate_boundary_predictions.py \
  --dataset pcontext59 --index 0 \
  --save-preview test/outputs/pc59_preview.png
```

该文件已存在时换一个名字。`--save-preview` 使用 Agg 保存，不依赖桌面环境。VS Code 也可直接选择新增的 **sim输出调试：PC59无窗口预览（保存PNG）** 配置，每次生成独立预览文件。原交互调试配置仍保留。

彩色预览图不能作为评价输入。需要导出整数预测标签时，另加 `--output calculate/runs/<新预测目录>`。预览失败或窗口仍在等待，不影响此前已经完成的标签导出；`simulation.json` 的状态描述的是模拟预测生成/导出。

## 函数调用树：调试时先看这里

**当前示例：GT 完整类别图 → 模拟预测完整类别图 → 评估器分别调用官方函数提取 GT/预测边界带 → 逐类交并计数 → Boundary IoU / mBoundaryIoU。** 一像素轮廓只用于观察与检查，不作为这条计分链的输入。下面按实际调用关系展开；省略打印、参数检查和绘图内部细节。

### A. 先看标签如何变成轮廓和评价边界带

入口：[debug_voc_boundary_masks.py](debug_voc_boundary_masks.py)，只显示和检查，不统计模型指标。

```text
main()
├─ load_first_voc_sample()                       → config, row, rgb, gt
│  ├─ data.load_config()                         读取类别、路径、边界比例
│  ├─ data.load_index() → rows[index]            固定验证集指定样本（序号从 0 开始）
│  ├─ data.read_gt(config, row)                  → 内部编号 GT 类别图
│  │  ├─ data.read_label()                       读取原始标签，核对 GT 哈希
│  │  └─ data.map_gt_labels()                    原始编号 → 内部类别编号
│  └─ Image.open(...).convert("RGB")             原图只用于显示
├─ extract_gt_contour_map(gt, ...)               → contour_map：一像素内轮廓
│  └─ 比较 GT 的 8 邻域                         不同类别相邻处标为本类轮廓
├─ label_boundary.label_to_boundary_map(gt, ...) → boundary_map, width_pixels
│  └─ 逐类调用官方 mask_to_boundary()            详见 C：得到实际评价边界带
├─ verify_boundary_masks(gt, boundary_map, config, contour_map)
│  └─ 官方逐类提取结果对照 + 轮廓包含关系检查     只检查，不累计指标
├─ create_debug_figure(...)                      区域 / 1px轮廓 / 评价带 / RGB叠加
└─ plt.show()                                   直接显示，不保存结果文件
```

### B. 再看模拟预测如何进入指标统计

入口：[debug_voc_boundary_iou.py](debug_voc_boundary_iou.py)。生成器只产生区域标签；评估器统一提边界和算分；绘图函数只展示收到的数组。

```text
main()
├─ load_first_voc_sample()                       复用 A：原始 GT → 内部类别编号 gt
├─ simulate_boundary_predictions.generate_prediction_cases(gt, ...)
│  ├─ select_simulation_classes()             当前帧自动选择目标与错类
│  ├─ prepare_prediction_labels()               复制已映射 GT 并保留 ignore
│  ├─ reference.copy()                          参考预测（不是 GT 自评，不保证得 1）
│  ├─ shift_label_map()                         平移完整区域，空位填指定类别
│  ├─ 改写目标区域像素                         部分漏检、全部漏检、错类、整图填充
│  └─ perturb_label_map()                       完整区域的平滑随机形变
│     ├─ rng.standard_normal() → gaussian_filter() → 按扰动因子缩放
│     └─ map_coordinates(order=0)               最近邻采样，每个像素保留一个有效类别
│                                               → cases：{场景名: H×W预测类别图}
├─ evaluate_prediction_cases(gt, cases, config)
│  └─ 每个场景独立执行：
│     ├─ BoundaryIoUEvaluator(...)              新建累计器，不混合不同模拟场景
│     ├─ evaluator.update(prediction_labels, gt_labels)
│     │  ├─ validate_dense_labels()             simulation=True 要求双方的 ignore 掩码相同
│     │  ├─ label_to_boundary_map(gt_labels)    完整区域 → 官方函数 → GT 边界带
│     │  ├─ label_to_boundary_map(prediction_labels)
│     │  │                                      完整区域 → 官方函数 → 预测边界带
│     │  └─ update_boundaries(pred_boundary, gt_boundary)
│     │     ├─ compute_official_boundary_statistics() → 默认官方 RLE 计数和 IoU
│     │     ├─ 仅 compare：备份模块的 NumPy 计数 → 核对两路计数和得分
│     │     └─ 累计本图计数
│     │                                         → 返回实际使用的边界图和带宽
│     └─ evaluator.result()                     → 项目指标字典
│                                               → 返回 results, boundary_maps 两个字典
├─ verify_boundary_masks(...)                    独立检查评估器输出的 GT 边界带
├─ create_prediction_figure(..., map_kind="labels")
│                                               展示 GT 和模拟预测的完整区域
├─ create_prediction_figure(..., map_kind="boundaries")
│                                               展示评估器返回的实际计分边界带
├─ create_score_figure(results, ...)             逐类指标和均值柱状图
└─ plt.show()                                   只打印和显示，不保存中间产物
```

不带参数运行 [simulate_boundary_predictions.py](simulate_boundary_predictions.py) 时，只执行“读选定样本 → 自动选类 → 生成区域预测 → 展示区域图”；带参数可按上节导出。两种模式都不调用官方边界提取或评估器。`update_boundaries()` 仍作为已有边界带的公共接口保留，但指标调试流程通过 `update()` 统一进入它。

### C. 共用核心：哪里调用官方算法，哪里计算分数

源码：[label_boundary.py](../scripts/label_boundary.py)、[官方 boundary_utils.py](../../../third_party/boundary-iou-api/boundary_iou/utils/boundary_utils.py)、[boundary_iou.py](../scripts/boundary_iou.py)。

```text
label_to_boundary_map(labels, num_classes, ratio, ignore_index=...)
├─ validate_dense_labels()                      检查 H×W、整数类型与类别范围
├─ get_official_boundary_function()             加载并缓存本工作空间的官方函数
├─ width_pixels = max(1, round(ratio × 图像对角线))
└─ 对 labels 中每个非 ignore 类别 c：
   ├─ class_mask = (labels == c).astype(uint8)   完整类别区域：0/1
   ├─ 官方 mask_to_boundary(class_mask, ratio)
   │  ├─ cv2.copyMakeBorder()                   图像外补 0
   │  ├─ cv2.erode(..., iterations=dilation)    3×3 核向内腐蚀 d 次
   │  └─ mask - mask_erode                      返回 0/1 内部边界带
   └─ boundary_map[boundary_band] = c           合并各类；非边界仍为 -1
                                                返回 boundary_map, width_pixels

count_boundary_intersection_union(gt_boundary, pred_boundary, num_classes)
└─ compute_official_boundary_statistics(...)    兼容旧函数名，现转发给官方 RLE 适配器
   └─ 返回 intersection、union                 两个长度 C 的计数数组
（原 bincount 实现保存在 boundary_iou_bak.py，仅 numpy/compare 显式调用。）

BoundaryIoUEvaluator.result()
├─ values[c] = self.intersection[c] / self.union[c]
│                                               并集为 0 则为 None
├─ supported_ids                               均值范围内、累计并集大于 0 的类别
├─ mean = 对 supported_ids 的 values 取平均      → mBoundaryIoU
└─ 返回 images、summary、per_class 等
   ├─ summary["mBoundaryIoU"]                   总体均值
   └─ per_class[c]                              类别名、累计交集/并集、BoundaryIoU
```

当前默认的官方计数路径（`iou_backend="official"`，`"compare"` 也会调用）：

```text
compute_official_boundary_statistics(gt_boundary, pred_boundary, C)
└─ 逐类提取 (gt_boundary == c)、(pred_boundary == c)
   └─ compute_binary_boundary_statistics(gt_mask, pred_mask)
      ├─ get_official_coco_module()             加载本地官方 cocoeval.py，缓存模块
      ├─ maskUtils.encode() × 2                二值边界带 → 无损 RLE
      ├─ maskUtils.iou([pred], [gt], [0])       官方采用的 IoU 内核，普通非 crowd 掩码
      ├─ maskUtils.merge() + area()            独立求交/并像素数，供跨图累计
      └─ 双空类记 NaN                          对外结果为 None，不参与均值
BoundaryIoUEvaluator.update_boundaries()
├─ compare：核对 NumPy / RLE 的计数及单图 IoU，不一致立即报错
└─ 累计 → result()                            默认官方逐类/均值；compare 另附两路差值
```

**官方负责边界提取；IoU 可选择原 NumPy 计数或官方使用的 RLE 内核，本项目负责类别组织和跨图汇总。** 完整官方 `COCOeval.computeBoundaryIoU()` 还有 `min(区域 IoU, 边界 IoU)` 规则，本模块只复用纯边界 IoU 部分，不运行实例匹配、AP/PQ 或 MMSegmentation 评价器。已提取的评价边界带不会再送入 `mask_to_boundary()`。

默认调试直接使用官方路径。需要重做对照时，在调用处传 `evaluate_prediction_cases(..., iou_backend="compare")`，终端会打印 `BoundaryIoU / OfficialIoU / |差值|`，图中红色短线标记官方均值。`iou_backend="numpy"` 显式使用备份中的旧计数；不传则为 `"official"`。

本次核对：VOC 固定序号 0、1、10 与 ScanNet 序号 0、1，每张 8 种模拟预测，共 40 组，两路逐类计数完全一致，单图及跨图汇总最大得分差值均为 0。另有 23 项自动测试通过，包含直接调用官方 `COCOeval.computeBoundaryIoU()` 的检查。这是算法一致性验证，不是模型成绩或全验证集评测。

### D. 换成模型真实预测后，入口如何衔接

入口：[eval_boundary.py](../scripts/eval_boundary.py)。与调试示例不同，这个正式入口会保存结果。

```text
main()
├─ parse_arguments() → data.load_config() → select_samples()
│  └─ 固定名单模式调用 data.load_index()；--gt 单文件模式不读名单
├─ BoundaryIoUEvaluator(...)                    循环外创建，同一个模型共用
├─ source_snapshot() / write_json()             记录代码、协议、输入和配置
├─ 对每个样本：
│  ├─ read_label_pair(config, row, args)         → gt, prediction：完整类别区域图
│  │  ├─ GT：data.read_gt()，或 read_label() → map_gt_labels()
│  │  └─ 预测：data.read_prediction()，或 read_label()；自评则 gt.copy()
│  └─ evaluator.update(prediction, gt)
│     ├─ validate_dense_labels()                检查编号和尺寸
│     ├─ label_to_boundary_map(gt, ...)         → gt_boundary
│     ├─ label_to_boundary_map(prediction, ...) → pred_boundary
│     └─ update_boundaries(pred_boundary, gt_boundary)
│        └─ 共用 C 的计数逻辑，累计所有样本
├─ evaluator.result()                           循环结束后计算数据集逐类分数和均值
└─ 保存 config.json / run.log / metrics.json / per_class.csv
   （--save-boundaries 才额外保存 .npy 边界图）
```

两个入口最终汇入同一个 `update_boundaries()`。**已有边界带直接调用它；完整类别区域调用 `update()`。** 已有边界图的提取比例由调用者保证一致，构造评估器时填写比例不会重新改变边界图。

### 断点速查：变量应该长什么样

| 推荐断点 | 重点变量 | 应看到什么 |
| --- | --- | --- |
| `load_first_voc_sample()` 返回后 | `gt`、`rgb`、`row` | GT：H×W 类别编号；RGB：H×W×3；row：样本路径记录 |
| `extract_gt_contour_map()` 返回前 | `contour_map` | H×W，-1 或类别 ID；只是一像素内轮廓，辅助显示 |
| `label_to_boundary_map()` 类别循环 | `class_mask`、`boundary_band`、`boundary_map` | 区域 uint8 0/1 → 边界带 bool → 合成图 int32 -1/类别 ID |
| 官方 `mask_to_boundary()` | `dilation`、`mask_erode` | 实际带宽与腐蚀后的内部区域；默认首图带宽 12px |
| `generate_prediction_cases()` 返回前 | `cases["random_perturbation"]` 等 | H×W int32 模拟图，有效区域为 0..C-1，GT ignore 保持 -1 |
| `compute_binary_boundary_statistics()` 返回前 | `gt_rle`、`pred_rle`、`official_iou`、`intersection`、`union` | 当前类别的官方分数与交并像素数 |
| `update_boundaries()` 累加之后 | `self.intersection`、`self.union`、`self.images` | 当前累计状态；同一模型多张图连续累加 |
| `result()` 返回前 | `values`、`supported_ids`、`mean` | 逐类分数、实际参与均值的类别和最终均值 |

调试模拟场景时，每个场景重新创建累计器，`images` 为 1；正式多图评估时同一累计器逐图增加。生成器输出完整类别区域图；评估器提取边界后才进入交并计数。RGB、黄色细轮廓和彩色展示图不参与算分。

## 第一步：检查和显示 GT 边界

先运行 [debug_voc_boundary_masks.py](debug_voc_boundary_masks.py)：读取 **VOC 固定验证集中 index 指定的样本**，检查已实现的类别边界提取，并直接显示图片。无需预测、无需启动参数，不保存图片、数组、日志或指标。

```bash
conda activate datasetProcess
python -B calculate/third_party_process/tests/debug_voc_boundary_masks.py
```

`-B` 让 Python 不新增字节码缓存。原图和 GT 路径、样本顺序都由已有配置与 `data.py` 决定；RGB 仅用 Pillow 打开用于对照。

窗口内容：

| 行 | 第 1 列 | 第 2 列 | 第 3 列 | 第 4 列 |
| --- | --- | --- | --- | --- |
| 第一行 | 原始 RGB | GT 类别图，灰色为 ignore | GT 推导的一像素内轮廓 | 配置带宽的评价边界带 |
| 之后每类一行 | 完整类别区域 mask | 一像素内轮廓 mask | 实际用于评价的边界带 mask | 边界带叠加 RGB，黄色细线标出一像素轮廓 |

黑白 mask 中白色=1、黑色=0。彩色图中背景也是一种有效类别，与非边界黑色区分。序号 0 是 `2007_000033`（background、aeroplane）；当前保留你选定的序号 1，即 `2007_000042`（background、train）。带宽由当前配置和该帧尺寸决定，不是一像素轮廓线。图中采用英文标题以避免缺失中文字体，代码注释为中文。

**这三种掩码不要混淆：**

```text
GT 类别标签 → 类别区域 mask（整个飞机区域）
                 ├─ 与 8 邻域比较 → 一像素内轮廓（本次新增，仅辅助显示）
                 └─ 官方 mask_to_boundary → d 像素内部边界带（实际参与交并比）
预测类别标签 → 预测类别区域 mask → 官方 mask_to_boundary → 预测边界带
GT 边界带 + 预测边界带 → 逐类 Boundary IoU → mBoundaryIoU
```

`extract_gt_contour_map()` 直接从 GT 提取一像素内轮廓：已知类别像素的 8 邻域有不同编号就标为轮廓，图像外作为非类别。ignore 本身不生成轮廓，邻近的已知类别轮廓保留。这是明确约定下的离散标签轮廓，不是另一份额外标注的边界 GT。脚本检查它与官方一层腐蚀的输出一致，且属于实际评价边界带的一部分。

官方函数的输入是**完整区域掩码**，不需要先提细轮廓再输入。新增细轮廓显示不改变评价带宽和任何得分；后续模拟脚本中的 `gt_boundary` 仍表示评价边界带。细线在缩小的总览中可能不明显，可用绘图工具栏放大查看。

脚本直接检查：GT 未被修改；RGB/GT 尺寸一致；合成边界图的形状和编号正确；ignore 不作为类别；每类边界都在自身区域内；全部 21 类的边界 mask 与官方二值提取结果逐像素一致。没有出现的类别也检查为空。

VS Code 选择 `datasetProcess` 解释器，打开该脚本后直接“调试当前 Python 文件”。建议断点：

1. `load_first_voc_sample()` 返回后：观察 `row`、`rgb`、`gt`。
2. `label_to_boundary_map()` 内部：观察 `class_mask`、`boundary_band`、`boundary_map`；需要查看官方代码可设置 `"justMyCode": false`。
3. `verify_boundary_masks()`：观察 `boundary_mask` 与 `expected` 是否一致。
4. `extract_gt_contour_map()` / `create_debug_figure()`：观察区域、1px 轮廓、评价带及叠加图。

窗口支持 Matplotlib 工具栏缩放查看细节，关闭窗口结束脚本。需要可用的 WSLg/图形桌面和 Matplotlib 交互后端；仅设置 `DISPLAY` 并不保证能够连接桌面。无桌面会话可在内存中调用 `create_debug_figure()` 检查绘制，但不会自动落盘。

`test_boundary_v2.py` 是原有自动回归检查，会在临时目录测试文件读写；`test_official_boundary_iou.py` 核对两路计算、双空类、跨图汇总和实际官方方法的区别，不写结果文件。交互调试直接运行上述示例即可。

## 第二步：从模拟区域预测跑通边界统计

```bash
# 完整流程：生成预测区域 → 官方边界提取 → 指标 → 三张对照图。
python -B calculate/third_party_process/tests/debug_voc_boundary_iou.py

# 只观察生成的区域预测，不算分、不提边界。
python -B calculate/third_party_process/tests/simulate_boundary_predictions.py
```

### 输入输出与职责

| 函数 | 输入 | 输出 / 职责 |
| --- | --- | --- |
| `generate_prediction_cases()` | GT 完整类别标签、类别数、扰动参数 | `{场景名: 预测类别图}`；仅生成，不调用边界算法 |
| `evaluate_prediction_cases()` | GT 类别图、预测场景字典、配置 | `(results, boundary_maps)`；调用现有 `BoundaryIoUEvaluator.update()` |
| `results[name]` | — | 该场景的逐类计数、Boundary IoU、mBoundaryIoU |
| `boundary_maps[name]` | — | 评估器实际使用的 `gt_boundary`、`pred_boundary`、`width_pixels` |
| `create_prediction_figure()` | 显式指定 `map_kind="labels"` 或 `"boundaries"` 的数组 | 纯绘图，既不提取边界，也不计算指标 |

模拟图与 GT 同尺寸。内存中调用 `update(prediction, target, simulation=True)`，先校验两侧 ignore 掩码完全一致，再分别逐类调用官方 `mask_to_boundary()`。真实模型调用 `update(prediction, target)`，仍须在全图输出有效类别。

### 模拟规则

默认选本帧面积最大的非背景类作为目标，错类优先选本帧未出现的非背景类。平移或形变从图外、ignore 采样到有效区域时，以及模拟漏检时，都需要在有效区域给出一个类别。含背景协议默认填背景。无背景协议默认填本帧除目标外编号最小的类别，只有单一前景类时改用错类。这样漏检在有效区域中仍会产生误差，可能增加预测中出现的类别。可用 `--fill-class-id` 指定填充类别，case 3、4 要求它与目标不同。所有场景最后都恢复原 GT 的 ignore 位置。

| 场景 | 现在修改什么 | 看什么 |
| --- | --- | --- |
| `reference_prediction` | 原样复制映射后 GT | 有可评价支持的指标应为 1 |
| `small_shift` / `large_shift` | 整张类别区域图平移 3px / 12px | 区域错位后，两侧的评价边界带如何重叠 |
| `partial_missing` | 从左侧将 50% 所选目标的区域像素改为填充类 | 新切口会产生新轮廓 |
| `target_missing` | 整块所选目标区域改为填充类 | 目标得 0，填充类边界也重新计算 |
| `wrong_class` | 整块所选目标区域改成自动选择的错误类别 | 目标漏检、错类误检，以及背景边界的变化 |
| `all_fill_class` | 所有有效像素改为填充类 | 观察有效区的边界 |
| `random_perturbation` | 对完整类别区域施加平滑随机形变 | 每类区域变化后，再用同一带宽提取边界 |

旧场景 `perfect` 改名为 `reference_prediction`，`empty_prediction` 改名为 `all_fill_class`。若某帧只有背景与一个目标类别，则 `target_missing` 和 `all_fill_class` 结果相同是正常现象。旧的直接删边界所得到的 0.75、0.5 等分数不再作为本流程的预期值。需要纯 GT 自评时，仍可使用正式入口的 `--gt-as-prediction`。

### 修改扰动因子与断点

```python
cases = generate_prediction_cases(
    gt, len(config["classes"]),      # 注意：传完整 GT 标签，不传 gt_boundary。
    ignore_index=config["ignore_index"],
    background_id=0,                 # VOC21 和 PC-60。无背景协议用 None。
    perturbation_factor=6.0,         # 最大采样位移，单位 px；0 不形变参考预测。
    smooth_sigma=12.0,               # 大则起伏平缓，小则波动密集。
    random_seed=42,                  # 固定种子，比较不同幅度。
)
results, boundary_maps = evaluate_prediction_cases(gt, cases, config)
```

随机过程为“二维噪声 → 高斯平滑 → 缩放 → 最近邻反向采样”。因子为 0 时等于映射后 GT，得分不保证随因子严格单调。

断点顺序为 `prepare_prediction_labels()` 查看原始 ignore 掩码 → `generate_prediction_cases()` 看区域变化 → `evaluate_prediction_cases()` → `BoundaryIoUEvaluator.update()` → 官方 `mask_to_boundary()` → `compute_binary_boundary_statistics()` → `result()`。

每个场景单独建累计器，同一模型的多张图才共用累计器。终端打印交集、并集和得分；Matplotlib 分别显示区域预测、实际评价边界带、指标柱状图，不保存图片、数组或结果文件。未出现且无预测的类别为 `None/null`，不参与均值；错类误检仍会计入。


### 切换任意帧与指定扰动类别

`load_first_voc_sample()` 保留历史函数名，已经支持序号参数。修改默认 `index` 只影响未显式传参的调用；`debug_voc_boundary_iou.py` 当前显式传 `index=1`，切帧应修改该调用处，例如 `load_first_voc_sample(index=10)`。范围为 0..1448，越界会明确报错，原固定名单不变。

现在不用把目标写死为飞机。例如 `2007_000042` 只有背景 0 和 train 19，自动选择 train；终端打印本次目标和错类名称。你也可在入口的 `select_simulation_classes()` 中显式指定 `target_class_id` 和 `wrong_class_id`，选择结果会传入生成器；指定的目标必须在本帧存在，否则报错并列出本帧实际类别。

```python
config, row, rgb, gt = load_first_voc_sample(index=1)
# 自动选类：可替换 index 到其他帧，不再依赖某个固定类别。
cases = generate_prediction_cases(gt, len(config["classes"]), background_id=0,
                                  ignore_index=config["ignore_index"],
                                  target_class_id=None, wrong_class_id=None)
# 如果要分别观察本帧的每个目标类别，可遍历实际类别，单独调用生成器和评估器。
for class_id in np.unique(gt):
    if class_id in (config["ignore_index"], 0):
        continue
    per_class_cases = generate_prediction_cases(gt, len(config["classes"]), background_id=0,
                                               target_class_id=int(class_id))
```

平移、随机形变作用于整帧；部分漏检、目标漏检和错类仅作用于所选目标，其他类别保持参考预测。仅背景或全 ignore 帧没有非背景目标时，返回 `(None, None)`：这三个目标相关场景保持参考预测，并在终端提示；仍可完成整帧预测和指标统计。全 ignore GT 不被伪造为已标注区域，评分继续遵循当前 V2 协议。二分类时错类可退回背景，不再要求固定存在 bird=3。


## IoU / mIoU 回归

`IoU_test.py` 覆盖官方区域统计、空类/ignore/误检、跨图累计、float32 计数精度边界、ScanNet 映射，以及已有 5 张 VOC 模拟预测与完整 MMSegmentation 接口的对照。使用 `datasetProcess` 环境：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s calculate/third_party_process/tests -p IoU_test.py -v
```

评估入口、指标口径和实测结果见 [scripts 使用说明](../scripts/README.md#区域-iou--mioummsegmentation)。
