# Manoify 工程架构

[English](ARCHITECTURE.md) · 当前源码

Manoify 把手部观测转换成可编辑、可回放的 MANO 参数。已有关键点或网格时，直接使用 Python 库或命令行。单图预测层可替换，视频在跟踪后可直接预测原生 MANO 或拟合二维关键点。已有完整的 MANO45 参数时，可以直接解码。

单图模型由 `predictors.py` 按名称加载，`export_predictor.py` 只在准备推理文件时使用。HaMeR 与 WiLoR 原生矩阵经 `native_mano45` 处理，MobRecon 与 Graphormer 输出注册顶点，RTMPose 输出二维观测。A2J-Transformer+ 从单张 RGB 图预测关节像素和相对深度，利用内参及中性手掌尺度估计腕深，经反投影进入 `joints3d` 路径。工作台按 21 点计算三维残差，导出时保留估深标识。调用方显式传入 `source="hamer"` 或 `"wilor"` 仍按旧接口读取顶点。分阶段评分由 `benchmark.py` 完成。

## 一次请求经过哪些模块

```mermaid
flowchart TD
    PY["Python · manoify.fit"] --> AD["adapters.py 规范化观测与路由"]
    PRED["可选单图预测器"] -->|参数、网格或关节| PY
    API -->|三维单图| PRED
    CLI["命令行 · __main__.py"] --> AD
    UI["浏览器 · workbench/app.js"] --> API["server.py 与 Engine"]
    API --> IMG["图像或视频 · 检测、跟踪与关键点"]
    IMG --> SOL["按输入选择求解器"]
    API --> IO["annotations.py · 结构化观测与工作台导出"]
    IO --> SOL
    IO -->|已有参数| REPLAY
    FIT --> IO
    AD --> SOL
    SOL <-->|迭代计算几何与残差| MODEL["models.py · MANO 前向模型"]
    SOL --> FIT["每只手的姿态、手型与刚体变换"]
    FIT --> EXPORT["mesh.py · 导出 MANO45"]
    AD -->|已有 MANO45| REPLAY["直接回放"]
    EXPORT --> REPLAY
    REPLAY --> GEO["关节与网格"]
    FIT --> GEO
    GEO --> EVAL["evaluate.py 与 benchmarks/"]
    REF["独立参考标注"] --> EVAL
```

- **Python** 从 `manoify/__init__.py` 导入。`fit(data, model=model, mode="auto")` 在 `adapters.py` 选择路径，返回的 `route` 记录选项。显式 `fit(model, points, camera)` 直接进入二维求解。
- **命令行** 由 `manoify/__main__.py` 读取文件和选项。`--auto` 与 Python 共用路由逻辑，另存 `route.json`。
- **工作台** 由 `workbench/server.py` 管理请求与任务。`engine.py` 中的 `Engine` 调度求解、编辑和回放。`annotations.py` 解析输入，导出带源帧号的 JSON 或 NPZ 及单帧 OBJ。CLI 与工作台共享 MANO45 参数定义，工作台另外保存观测与视频上下文。
- **运行环境** 由 `paths.py` 解析模型与示例路径，`devices.py` 负责设备选择与推理显存不足时的回退。`media.py` 统一管理视频解码器和临时文件。
- **模型层** 的 `Mano` 通过 `smplx` 加载用户提供的可信、已获授权的单侧 MANO 文件。`Skeleton` 可在没有模型文件时演示关节拟合，无法导出真实 MANO 参数。

下文路径相对源码根目录。安装 wheel 后，`workbench/` 对应 `manoify.workbench`，两份架构说明位于安装前缀下的 `share/doc/manoify/`。

## 从输入选择拟合路径

`B` 是输入行数，同一批使用同侧模型。二维和三维关节先统一为腕、拇指、食指、中指、无名指、小指的 21 点顺序。`mode="auto"` 使用以下路径。

| 输入 | 方法 | 实际求解内容 |
| --- | --- | --- |
| `points [B,21,2]` 像素和 `camera [B,4]` | `joints2d` · `solver.fit` | 用手掌几何初始化，Adam 优化透视重投影。内参顺序为 `fx, fy, cx, cy` |
| `joints_3d [B,21,3]`，单位 `m` 或 `mm` | `joints3d` · `solver.fit_3d` | 自动模式默认批量 LM 拟合三维关节。直接调用 `fit_3d` 默认 Adam |
| 同一只手的多帧三维关节，加单个 `track_id` | `sequence` · `sequence.fit_sequence` | 自动共享手型，每帧独立估计姿态和刚体变换。普通批次默认逐行独立 |
| `mano_vertices [B,778,3]`，MANO 顶点顺序 | `mesh` · `mesh.fit_mesh` | LM 按顶点对应关系拟合。仅有相同顶点数无法确认对应关系 |
| 其他拓扑的 `vertices`、`faces` 和 21 个 `joints_3d` 锚点 | `surface` · `transfer.fit_surface` | 先对齐关节，再用 Adam 优化双向表面距离，可降低腕部权重 |
| `manoify.mano45.v1` | `replay` · `mesh.replay_mano45` | 同侧原生 45 维模型直接解码，跳过迭代 |

### 初值、观测与约束

二维拟合时，`initial_pose` 提供起点。每次迭代都会从当前 MANO 参数计算三维关节，再投影回图像，与输入像素比较。可选的 `joints_3d` 引导初始朝向和早期求解，后续影响由 `guide_weight` 控制。只提供二维点和内参也可运行。单目深度、手型与遮挡处姿态可能有多种解释。

关节末列可附置信度。`weights [B,21]` 在映射到统一关节顺序后与置信度相乘，零权重排除该观测。初始化仍需要足够的有效手掌点。独立同拓扑网格可用 `[B,778]` 顶点权重。异拓扑路径的关节权重只约束锚点。

在 `adapters.py` 里显式指定 `source="hamer"` 或 `"wilor"` 可读取上游 `pred_vertices`。MediaPipe 图像坐标与世界坐标走不同路径。接入新模型时，先核对左右手、镜像、关节顺序、单位和相机坐标，再复用已有求解器。工作台中的 WiLoR 检测器只负责定位手和判断侧别。

### 何时联合多帧或多视角

- **三维关节序列** 可以共享手型。`sequence.py` 的 `offsets` 模式还能建模关节定义偏移，偏移作用于关节预测，网格仍由 MANO 解码。
- **同步网格** 通过 `views` 为每行提供 `hand_id`、`sync_id`、`camera_id`、`camera_to_world` 旋转。`multiview.prepare_views` 按手和时刻分组，将有效网格转到统一轴向并以腕为原点。融合结果保留世界轴方向，绝对世界位置需要额外信息。`views.weights` 可排除整路观测，`route.input_rows` 和 `route.skipped_rows` 可追溯来源。`sequence="shape"` 共享手型，`"smooth"` 再加入弱时序约束。
- **几何精修** 由 `joint.py`、`kinematics.py`、`surface.py` 和 `collision.py` 提供。可选运动学约束及手部自穿插修正。`standard` 先按穿透深度修正，`annotation` 对仍有穿插的样本从原解重试局部 SDF，沿用同一位移预算。
- **视频手物接触** 从已有时序结果派生独立作业。`interaction.py` 运行外部 TactoHand，按手别和源帧号对齐接触概率。`grasp.py` 负责选点、抓握稳定和自穿插约束。提供相机内参、距离场及同步物体轨迹时可在物体系防滑。预计算场景由源码树中的独立只读程序 `demos/replay` 回放。工作台接口和安装包不提供该演示。

`workbench/objects.py` 负责距离场的显示网格、刚性变换检查和局部抓握估计。隐式模式按连续接触区间求刚体参考形状，每步用无尺度 Kabsch 对齐参考点和当前锚点，以残差作为软约束。间断处重新建立局部坐标系。标定物体由外部输入提供轨迹与物体几何，可单独显示。防滑求解需要距离场和相机系手部位置。
- **可选标定** 位于 `calibration.py` 和 `regional.py`。学习跨拓扑对应需要配对数据，估计多视角网格误差需要质量标定。基础几何拟合可直接处理新用户。

## 工作台怎样处理视频

```mermaid
flowchart TD
    V["原视频"] --> S["按步长取帧"]
    S --> T["检测与单手跟踪或固定框"]
    T --> P["裁剪、变换内参、RTMPose"]
    T --> N["HaMeR 或 WiLoR 原生 MANO"]
    N -->|直接回放| O
    N --> M["三维关节软约束与时序优化"]
    M -->|可选共享手型与防自穿插| O
    P --> F["有效的 21 点观测"]
    F --> A["逐帧求解"]
    A -->|联合模式| B["共享手型，可加时序约束"]
    B --> O["实际拟合帧和源帧号"]
    A -->|逐帧模式| O
    V --> R["原片对照"]
    O --> R
    O --> D["参数和网格导出"]
    R --> H["短间隔插值或保持"]
```

**原生视频**　`native_video.py` 将左手裁剪镜像，预测后用反射矩阵共轭变换还原左手旋转。`Engine.native_sequence` 解码原始腕相对关节用于对照。原生输出保留逐帧预测。精修以三维关节为软约束，对连续采样段内的关节二阶差分加罚，优化 45 维姿态和全局旋转。共享手型取整条轨迹的逐维中位数。防自穿插模式加入动态分离平面。抓握稳定从网络初值重新求解。普通原生视频的腕平移为零。加载标定物体时，`interaction.position_track` 借助二维关键点估计腕部平移，原始三维关节仍以手腕为原点。

1. `Engine.media` 读取输入。`detection.py` 可用 WiLoR 或 MediaPipe，`video.HandTrack` 跟踪一个目标。相机参数缺失时工作台估计内参。裁剪框与像素坐标、相机内参使用同一变换。
2. `Engine.solve` 对有效观测执行二维拟合，使用 30 维 PCA 姿态。启用时序时，`video.continuous_seed` 选择连续的初值。`video.refine_sequence` 联合优化共享手型、逐帧姿态、旋转和腕位置。时序项约束腕相对关节和腕位置的速度变化，考虑帧间隔，在长缺口处断开。
3. `app.js` 与 `view.js` 显示输入、重投影和三维结果。编辑真实观测并重新拟合会重新求解视频序列。`review.py` 和 `review.js` 区分实际拟合、跳采、漏检与无效观测。
4. 原片对照按源时间显示。两次成功拟合相隔不超过两倍采样步长时可插值，更长缺口和片尾保持上一次结果。首个有效帧前只显示原片。也可全程选择保持。插值与保持只供观看，不增加拟合帧或可编辑观测。

## 输出与回放

`mesh.export_mano45` 将 PCA 参数展开，保存 `format`、`side` 及下列字段。`B` 在这里表示输出结果数，多视角融合后可能少于输入行数。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `pose` | `[B,45]` | 15 个局部关节相对 MANO 均值的轴角参数偏移，单位弧度 |
| `shape` | `[B,10]` | 手型系数 |
| `rotation` | `[B,3,3]` | 全局旋转矩阵 |
| `translation_m` | `[B,3]` | 以米计的平移，按模型的腕原点解释 |

行向量变换为 `v_out = v_local @ rotation.T + translation_m`。解码得到 `joints_m [B,21,3]` 和 `vertices_m [B,778,3]`。工作台的可编辑结果还保存观测、相机和帧映射等上下文。需要继续修点时保留工作台结果。OBJ 保存当前帧网格，MP4 用于回看。

安装 MANO 依赖后，将 `MANO_DIR` 指向自己持有的模型目录，在源码根目录运行下例。示例读取随包附带的合成三维关节，并验证参数回放的一致性。

```python
import json
import os
from pathlib import Path

import torch
import manoify

model = manoify.Mano(Path(os.environ["MANO_DIR"]) / "MANO_RIGHT.pkl", pose_dim=45)
data = json.loads(Path("examples/hand3d.json").read_text(encoding="utf-8"))
result = manoify.fit(data, model=model, mode="auto")
params = manoify.export_mano45(model, result)
decoded = manoify.replay_mano45(model, params)
print(result["route"], decoded["vertices_m"].shape)
for field in ("joints_m", "vertices_m"):
    torch.testing.assert_close(decoded[field], result[field], atol=1e-6, rtol=0)
```

## 评测与扩展

`manoify/evaluate.py` 和 `benchmarks/` 在拟合流程之外计算指标。输入残差回答拟合保留了多少上游信息。相对独立参考标注的 MPJPE 和 MPVPE 才能衡量关节和网格重建精度。比较前固定关节定义、单位、对齐方式和样本范围，分别报告上游输出与拟合结果。只有关节参考时，保留关节指标和几何诊断。

| 变更 | 从哪里开始 | 重点验证 |
| --- | --- | --- |
| 新的关节定义或置信度 | `manoify/adapters.py` | `tests/test_adapters.py`、`tests/test_observations.py` |
| 新求解项或姿态限制 | `manoify/solver.py`、`manoify/mesh.py` | `tests/test_fit.py`、`tests/test_mesh_limits.py` |
| 标注交换与视频文件 | `workbench/annotations.py`、`workbench/media.py` | `tests/test_workbench_io.py` |
| 设备与推理回退 | `workbench/devices.py` | `tests/test_workbench_devices.py` |
| 视频拟合与显示 | `workbench/video.py`、`workbench/review.py` | `tests/test_workbench_video.py`、`tests/test_workbench_review.py` |
| 原生 MANO 视频 | `workbench/native_video.py` | `tests/test_workbench_native_video.py` |
| 视频手物接触、抓握稳定和物体防滑 | `workbench/interaction.py`、`workbench/grasp.py` | `tests/test_workbench_interaction.py` |
| 新的评价协议 | `manoify/evaluate.py`、`benchmarks/` | `tests/test_evaluate.py` 及同样本前后对照 |

源码包中的安装、调用、工作台和评测说明分别见 `README.zh-CN.md`、`docs/fitting.zh-CN.md`、`docs/workbench.md` 与 `docs/evaluation.md`。
