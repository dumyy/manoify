# Fit, replay and evaluate

[Project home](../README.md) · [Paired conversion](benchmark.md#paired-conversion) · [Visual examples](visualizations/README.md) · [Report](paper/Manoify.pdf)

Use [stage comparisons](predictors.md#compare-stages) to compare upstream inference, conversion and optional refinement. The older `manoify.evaluate` command reports a paired change before PA. The new command also pairs PA-valid IDs separately and records the excluded IDs.

三维关节直接调用 `fit_3d` 默认 Adam 180 步，自动模式默认 LM 15 步。历史 21 点网格恢复实验另设 30 维 PCA、LM 30 步、先验 10 和统一关节回归器。通用评分的 PA 只允许正旋转。FreiHAND 官方风格评分可能包含反射，分片工具提供单独的 `orthogonal` 统计。

[中文速查](#中文速查) · [Input adapters](fitting.md#unified-prediction-input) · [Physical checks](../benchmarks/README.md)

## A complete offline run

Run from the source tree after `python -m pip install .`:

```bash
python examples/compare.py --out runs/comparison
```

The example uses a seeded procedural rig, generates 12 clean and noisy joint sets, fits only the noisy coordinates and compares two estimates against the clean reference. Inspect `observations.json`, `fit/hand-0000.png`, `fit/predictions.npz` and `report.json`. This checks installation, data flow and units. It does not measure accuracy on captured hands.

## 中文速查

在源码根目录执行。以下步骤使用自己取得的右手模型。示例通过 `sample_ids` 保持输入行、参数和预测结果对应。先把关节转换为参数，再用原生 45 维模型独立回放，最后检查两次输出是否一致。

```bash
python -m pip install ".[mano]"
python -m manoify examples/hand3d.json --auto --mano models/MANO_RIGHT.pkl --pose-dim 30 --steps 30 --prior-weight 10 --save-npz --export-mano45 --obj --preview --out runs/fit
python -m manoify runs/fit/mano45.json --auto --mano models/MANO_RIGHT.pkl --save-npz --out runs/replay
python -m manoify.evaluate --dataset example --split synthetic --alignment none --reference runs/fit/predictions.npz --method replay=runs/replay/predictions.npz --out runs/replay-check.json
```

回放误差只验证参数往返。真实精度评测请使用独立参考标注作 `--reference`。每个方法传一次 `--method 名称=文件`，第一个方法是配对基线。命令行可在安装后从任意位置调用，按需替换输入路径。

- `none` 保留实际位置、旋转和尺度。`wrist` 只减各自的腕点。PA 额外按样本估计无反射相似变换。
- `mean_mm` 和 `p90_mm` 以每条有效输出的平均点误差为单位统计。先看 `n` 与总数 `samples`，再看配对项。漏报和非有限结果会单列。未预测网格的关节方法没有网格分数。
- `paired.delta_mm` 是同一批样本上当前方法相对首个方法的误差变化，负数表示改善。`distance_to_baseline_mm` 是两份输出之间的距离。以原网络为首个方法时，后者衡量转换偏移。只有真实参考能衡量重建精度。
- 同步视角融合时，同一输出对应的所有有效原始行必须有相同 ID。单视角基准通常每个机位一个 ID。若按时刻评测融合，请为每个时刻提供一条参考，并按相同坐标系和粒度准备基线。机位均值与时刻均值分表。
- 同一组固定手别、关节顺序、拓扑、坐标轴、标定、单位、划分和样本粒度。用训练数据确定先验与超参数，开发对照用验证集。记录是否使用标注手框、手别、额外相机和未来帧。

## Zero-shot 主评测

Zero-shot 描述 Manoify 拟合时可用的观测。上游模型的预训练经历、标注框、手侧、相机标定和时序窗口都在 `protocol` 里说明。对同一模型分别比较原预测、只由 21 点恢复、直接拟合网格。将学习对应关系、复用本人其他帧手型和额外物理精修的结果分开。原预测和其拟合分支按共同 ID 计配对差，漏报保留在总分母。

新清单建议增加 `"fit_context": {"track": "zero-shot", "calibration": null, "additional_frames": 0}`。同一清单内的拟合方法共用这一条件。目标来源配对校准填入校准版本或摘要，轨道为 `dataset-calibrated`。另用同一只手其他帧时，填入额外帧数并标为 `subject-adapted`。两者都有时保留校准标识。帧数不同的实验分开。程序检查声明的内部一致性，数据来源仍需独立核验。旧清单缺少声明时不自动归入主表。

先按来源枚举样本，再运行模型。以下命令只建立索引，逐文件读取并记录摘要。FreiHAND 从零开始按文件编号，HO3D 按数据包中的文本顺序，DexYCB S1 按人员、排序后的录制、相机、帧编号。DexYCB 需要 PyYAML，按全 -1 标注标记无效，保留原始整数索引。图像包与额外评分真值包须分别核验。

~~~text
python -m benchmarks.population freihand-v2 data/FreiHAND --split training --out runs/fh.json
python -m benchmarks.population ho3d-v3 data/HO3D --split train --out runs/ho.json
python -m benchmarks.population dexycb-s1 data/DexYCB --split val --out runs/dex.json
~~~

输出清单的 `ids` 是适用母集，`rows` 保留完整索引。分片打分用字符串 ID，DexYCB 写 CSV 时转换回原整数。用 [protocols.py](../benchmarks/protocols.py) 写预测文件。写入前检查缺失、重复、多余 ID 和非有限坐标。输入单位为米，顺序为腕点后接拇指至小指，指根至指尖。HO3D 输入完整正深度相机坐标，写出时还原原生 MANO 顺序并翻转 Y、Z。FreiHAND 保持输入坐标。DexYCB 输出以毫米计。相对坐标的结果只解释相对指标。写出成功只表示与给定清单相符。

~~~python
from benchmarks.protocols import write_hand_json

write_hand_json("pred.json", "ho3d-v3", index["ids"], ids, joints_m, vertices_m)
~~~

## 分片复算与断点恢复

在源码根目录用 `python -m benchmarks.sharded runs/manifest.json --out runs/scores`。该命令只复算已保存的预测。各分片使用下方 NPZ 格式，路径相对清单目录。清单示意如下，摘要替换成文件实际 SHA-256。

```json
{
  "dataset": "demo", "split": "synthetic", "unit": "image",
  "protocol": "same RGB crop, known side, wrist-first joints, metres",
  "alignment": "wrist", "orthogonal": false,
  "methods": ["raw", "fit"], "expected": 2, "ids": ["a", "b"],
  "parts": [
    {"ids": ["a", "b"], "archives": {
      "reference": {"path": "gt-0.npz", "sha256": "..."},
      "raw": {"path": "raw-0.npz", "sha256": "..."},
      "fit": {"path": "fit-0.npz", "sha256": "..."}
    }}
  ]
}
```

先从数据集官方索引和任务有效性规则固定完整的 `ids` 与 `expected`。再按此顺序切分并生成参考档案。每个分片内预测可以乱序或缺行，整片无结果时保留空 ID 向量和对应形状的零行数组。缺少档案与模型漏报分别处理。首个方法为配对基线。切勿从成功预测的 ID 反推母集。程序验证清单内部的一致性，数据集完整性仍需与官方索引独立核对。

再次执行相同命令复用校验通过的计分分片。清单、评分代码或数值库版本改变后使用新目录。每片保存逐 ID 结果，最终汇总按所有有效样本计算分位数，配对均值按共同 ID 数加权。先核对 expected、missing、各指标有效 n 和 PA 有效 n，再解释精度。

默认 PA 仅允许正旋转。安装 SciPy 并启用 `orthogonal` 可同时输出允许反射的相似对齐误差、反射次数，以及对齐网格的 F@5、F@15。两个 F 值取 0 到 1，阈值按毫米计。该选项只覆盖几何指标，不能替代数据集规定的关节定义、输入条件、有效帧规则或官方评测脚本。

## Bring predictions from any method

Use one archive per method and an independent reference archive, all prepared in the same coordinate system. The CLI flag `--save-npz` uses `sample_ids` from the input JSON. With `--export-mano45` it also carries the IDs into the replay file. Synchronized views of the same output share an ID. For external methods:

```python
from manoify.evaluate import save_predictions

save_predictions("reference.npz", ids, joints_m=gt_joints, vertices_m=gt_mesh)
save_predictions("raw.npz", ids, joints_m=raw_joints, vertices_m=raw_mesh)
```

```bash
python -m manoify.evaluate --dataset my-data --split val --alignment wrist --reference reference.npz --method raw=raw.npz --method fit=runs/fit/predictions.npz --out runs/metrics.json
```

| Array | Definition |
|---|---|
| `ids` | Unique nonempty strings [N], including side, frame and camera where applicable |
| `joints_m` | [N,21,3] wrist-first joints in metres, optional |
| `vertices_m` | [N,778,3] matching MANO indices in metres, optional |
| `wrist_m` | [N,3] optional explicit wrist, needed for wrist alignment without joints |

Supply at least one matching geometry field. Archive order can differ. Unknown or duplicate IDs are errors. Missing IDs and non-finite predictions are listed separately per method and metric. A collapsed prediction remains in the ordinary error count but has no defined PA score. Ground truth must contain complete, finite, non-collapsed geometry. Convert skeleton conventions and topology before scoring. Supply coordinates without inline confidence channels. Neither a zero placeholder nor an input fitting weight masks a reference label.

Each sample contributes one mean point distance in mm. Report the mean, 90th percentile and per-ID errors. `none` preserves absolute positions. `wrist` subtracts only each hand's wrist. PA separately permits translation, uniform scale and proper rotation, independently for joints and vertices. Report coverage alongside these metrics. The first method is the baseline. Paired deltas use the intersection of valid IDs, with negative values indicating improvement. Distance to the baseline measures output displacement. It is a conversion loss only when the baseline is the source geometry.

## Comparison protocol

Keep subsets and observation budgets explicit. Use the same joint regressor and fingertip indices within a table. Compare raw network output, joint-only reconstruction, direct mesh fitting and optional contact refinement independently. Put multiview and offline sequence methods in separate columns with their synchronization and extra inputs documented. Count each output once for per-time metrics. For a per-camera metric, explicitly transform the fused output back to each camera and report the resulting weighting.

Record hardware, initialization, batch size, timed stages, model version and calibration split alongside the report. Measure solver throughput separately from inference, data loading and scoring. Warm up first and synchronize GPU timings. The scorer reads saved geometry only. Its file hashes identify the compared archives. Inputs, data splits and observation conditions remain the caller's responsibility.
