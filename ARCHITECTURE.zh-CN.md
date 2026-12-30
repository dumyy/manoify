# Manoify 工程架构

[English](ARCHITECTURE.md) · [项目首页](https://github.com/dumyy/manoify/blob/main/README.zh-CN.md) · [拟合指南](https://github.com/dumyy/manoify/blob/main/docs/fitting.zh-CN.md) · [可视化](https://github.com/dumyy/manoify/blob/main/docs/visualizations/README.zh-CN.md) · [技术报告](https://github.com/dumyy/manoify/blob/main/docs/paper/Manoify.pdf)

Manoify 把手部观测转换成可编辑、可回放的 MANO 参数。已有关键点或网格时，直接使用 Python 库或命令行。单图预测层可替换，视频在跟踪后可直接预测原生 MANO 或拟合二维关键点。已有完整的 MANO45 参数时，可以直接解码。

单图模型由 `predictors.py` 按名称加载，`export_predictor.py` 只在准备推理文件时使用。HaMeR 与 WiLoR 原生矩阵经 `native_mano45` 处理，MobRecon 与 Graphormer 输出注册顶点，RTMPose 输出二维观测。A2J-Transformer+ 从单张 RGB 图预测关节像素和相对深度，利用内参及中性手掌尺度估计腕深，经反投影进入 `joints3d` 路径。工作台按 21 点计算三维残差，导出时保留估深标识。调用方显式传入 `source="hamer"` 或 `"wilor"` 仍按旧接口读取顶点。分阶段评分由 `benchmark.py` 完成。

## 一次请求经过哪些模块

![Python、命令行和工作台按输入选择观测拟合或原生参数回放，生成统一标注](docs/assets/architecture.png)

Python 和命令行共享自动路由。工作台先识别媒体或记录类型，再调用对应的拟合或回放路径。

| 输入 | 代码入口 | 接下来做什么 |
| --- | --- | --- |
| Python 或 CLI 的结构化数据 | `adapters._auto_input` | 自动模式统一观测定义，再选择拟合或解码 |
| 单张 RGB 图像 | `Engine.photo` 或 `Engine.media` | 预测参数、网格或关节。RTMPose 走二维拟合 |
| 导入的观测 | `annotations.observations` | `Engine.solve` 拟合关节或同拓扑顶点，`Engine.multi` 融合同步标定的同拓扑网格 |
| 已保存的工作台标注 | `Engine.restore` | 解码参数并恢复已保存的观测，跳过拟合 |
| 视频 | `Engine.media` | 转入[视频的两条处理路径](#工作台怎样处理视频) |

`annotations.export` 只在请求导出时写出结果。编辑二维观测后可主动发起重拟合。评测独立运行。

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
- **可选标定** 位于 `calibration.py` 和 `regional.py`。学习跨拓扑对应需要配对数据，估计多视角网格误差需要质量标定。基础几何拟合可直接处理新用户。

## 工作台怎样处理视频

![采样跟踪后，二维重投影和原生三维预测分别进入各自的时序模式](docs/assets/video.png)

| 路径 | 优化内容 | 坐标系 |
| --- | --- | --- |
| RTMPose | 逐帧拟合、共享手型或共享手型加时序优化 | 估计相机系腕部平移。内参估计会影响尺度精度 |
| HaMeR 或 WiLoR | `direct` 保留预测，`smooth` 优化姿态与旋转，`temporal` 再固定全段中位手型，`physical` 额外抑制自穿插 | 默认腕相对坐标，标定定位后才进入相机系 |

原生路径少于 3 个有效帧时自动回到直接输出。修改**二维**观测并请求重拟合会重新求解整段视频。原生三维精修使用网络预测的关节作为软约束。两条路径都只导出实际处理的帧，插值和保持仅供回看。

**原生视频**　`native_video.py` 将左手裁剪镜像，预测后用反射矩阵共轭变换还原左手旋转。`Engine.native_sequence` 解码原始腕相对关节用于对照。原生输出保留逐帧预测。精修以三维关节为软约束，对连续采样段内的关节二阶差分加罚，优化 45 维姿态和全局旋转。共享手型取整条轨迹的逐维中位数。防自穿插模式加入动态分离平面。抓握稳定从网络初值重新求解。普通原生视频的腕平移为零。加载标定物体时，`interaction.position_track` 借助二维关键点估计腕部平移，原始三维关节仍以手腕为原点。

1. `Engine.media` 读取输入。`detection.py` 可用 WiLoR 或 MediaPipe，`video.HandTrack` 跟踪一个目标。相机参数缺失时工作台估计内参。裁剪框与像素坐标、相机内参使用同一变换。
2. `Engine.solve` 对有效观测执行二维拟合，使用 30 维 PCA 姿态。启用时序时，`video.continuous_seed` 选择连续的初值。`video.refine_sequence` 联合优化共享手型、逐帧姿态、旋转和腕位置。时序项约束腕相对关节和腕位置的速度变化，考虑帧间隔，在长缺口处断开。
3. `app.js` 与 `view.js` 显示输入、重投影和三维结果。编辑真实观测并重新拟合会重新求解视频序列。`review.py` 和 `review.js` 区分实际拟合、跳采、漏检与无效观测。
4. 原片对照按源时间显示。两次成功拟合相隔不超过两倍采样步长时可插值，更长缺口和片尾保持上一次结果。首个有效帧前只显示原片。也可全程选择保持。插值与保持只供观看，不增加拟合帧或可编辑观测。

## 几何精修与手物接触

![掌侧接触概率、标定电钻和投影到手背视角的四个防滑锚点](docs/assets/contact.png)

左图从蓝到红表示 TactoHand 接触概率由低到高。右图换到同一抓握的手背视角，绿点标出选中的四个锚点。物体位姿来自标定，仅凭接触概率无法确定物体的位置。

- **手部几何。** 关节活动范围和自穿插检查只需要手模型。技术报告第 3.10 节给出了独立的拟合后修正方法。
- **只有视频。** `interaction.analyze` 按源帧号对齐外部预测。查看接触热图无需物体数据。满足条件的时序结果可稳定多指间距，或借助至少三个非共线锚点估计局部抓握刚体。原生路径从网络初值重新优化。
- **有标定物体。** 提供相机内参、物体有符号距离场和逐帧物体到相机的变换，才能约束穿透与物体系下的滑动。原生路径用二维点辅助定位手腕，手指仍受三维观测约束。仅显示物体网格不会启用防滑求解。

工作台通过 `server.replay_grasp` 和 `Engine.restore` 载入已配置的本地示例。[查看回放示例](https://github.com/dumyy/manoify/blob/main/docs/visualizations/README.zh-CN.md#手物接触)或[准备标定数据](https://github.com/dumyy/manoify/blob/main/docs/interaction-datasets.md)。安装包不含示例原片、权重或场景文件。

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
