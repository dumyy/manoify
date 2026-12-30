# Manoify — A Unified MANO Fitting and Hand Annotation Framework

[English](README.md) · [拟合指南](docs/fitting.zh-CN.md) · [工作台](docs/workbench.md) · [工程架构](ARCHITECTURE.zh-CN.md) · [评测结果](docs/benchmark.md) · [版本记录](CHANGELOG.md)

Manoify 将手部关键点、网格和模型预测转换为可编辑的 MANO 标注。已有 MANO 参数可以直接回放，也可以按需精修。

```text
RGB 图像或视频 → 可选预测器
                 ├─ RTMPose                → 二维关键点
                 ├─ A2J-Transformer+       → 三维关节
                 ├─ MobRecon / Graphormer  → 手部网格
                 └─ HaMeR / WiLoR          → MANO 参数

模型预测或直接导入的观测
  ├─ 二维关键点 + 相机内参  → 重投影拟合
  ├─ 三维关节               → 三维关节拟合
  ├─ 同拓扑网格             → 对应顶点拟合
  ├─ 异拓扑网格 + 关节锚点  → 表面拟合
  └─ 原生 MANO 参数         → 直接回放
             ↓
Manoify · 按需联合求解或精修
  ├─ 单帧    → 关节活动范围与自碰撞约束
  ├─ 多视角  → 融合标定相机下的观测
  └─ 时序    → 共享手型与时序一致性
             ↓
MANO45 → 姿态 · 手型 · 全局旋转 · 平移
       → 网格 · 21 个关节点
       → 检查 · 编辑 · 导出 · 回放
```

## 快速试跑

在 Python 3.10 或更高版本的虚拟环境中，从源码根目录运行离线 CPU 示例。

```bash
python -m pip install .
python examples/compare.py --out runs/comparison
```

打开 `runs/comparison/fit/hand-0000.png` 和 `runs/comparison/report.json`。示例用简化骨架拟合合成关节，无需下载权重。生成 MANO 网格还需安装 `.[mano]` 并准备[授权模型文件](docs/fitting.zh-CN.md#使用-mano)。

[查看合成骨架示例](examples/preview3d.png)

## 按输入选择路径

| 已有数据 | 推荐入口 |
| --- | --- |
| [二维关键点](examples/hand.json)和相机内参 | [透视拟合](docs/fitting.zh-CN.md#透视拟合二维关键点)。缺失点权重设为零，单目深度仍有歧义 |
| [三维关节](examples/hand3d.json) | [三维拟合](docs/fitting.zh-CN.md#直接拟合三维关节)，明确单位和骨架定义 |
| 手部网格 | 拟合 [778 个同拓扑顶点](docs/fitting.zh-CN.md#从同拓扑网格恢复参数)，或为[异拓扑表面](docs/fitting.zh-CN.md#异拓扑网格转-mano)提供锚点 |
| 原生 MANO 参数 | [转换并直接回放](docs/predictors.md#中文使用)，可跳过优化 |
| 同步多机位 | [融合已标定的多视角网格](docs/fitting.zh-CN.md#同步多视角网格)，按需共享手型或弱平滑 |
| RGB 图片或视频 | [准备预测器](docs/predictors.md#中文使用)，在本地工作台检查和编辑 |

准备好右手 MANO 模型后，可以直接查看自动选择的拟合路径。

```python
import json
from pathlib import Path
import manoify

data = json.loads(Path("examples/hand3d.json").read_text())
model = manoify.Mano("models/MANO_RIGHT.pkl", pose_dim=45)
result = manoify.fit(data, model=model, mode="auto")
print(result["route"])
```

批次维度、观测权重、坐标约定及显式指定来源见[统一输入接口](docs/fitting.zh-CN.md#统一输入接口)。

## 本地标注工作台

```bash
python -m pip install ".[workbench]"
manoify-workbench --open
```

授权模型放在 `models/`，或在启动前设置 `MANO_DIR`。Windows 环境检查和模型路径见[安装与启动](docs/workbench.md#安装与启动)。下列功能以当前源码为准，早期 0.9.0rc1 归档只包含其中一部分。

- **视频**　跟踪单手。HaMeR、WiLoR 及其 AnyHand 版本提供腕相对三维姿态。RTMPose 提供二维观测，用于重投影拟合和腕部平移估计。两条路径都可选共享手型和时序优化。
- **设备**　工作台优先使用 CUDA，启动前设置 `MANOIFY_DEVICE=cpu` 可强制使用 CPU。右侧「检查」显示各阶段设备，详见[配置说明](docs/workbench.md#计算设备)。

### 示例 · 从抓握视频到手物标注

```text
RGB 视频
  ├─ HaMeR 或 WiLoR（可选 AnyHand 权重）→ 初始 MANO 姿态与手型
  ├─ RTMPose → 用于定位手腕的二维关键点
  └─ TactoHand → 每个手部顶点的接触概率
         │
         │    标定数据
         │      ├─ 相机内参
         │      ├─ 物体网格 → 有符号距离场
         │      └─ 逐帧物体到相机的六自由度位姿
         ▼      ▼
Manoify
  ├─ 时序拟合 → 三维关节软约束、共享手型、时序一致性
  ├─ 手物对齐 → 腕部平移、表面接触、自碰撞与物体穿透惩罚
  └─ 防滑精修 → 选取稳定接触点，约束其在物体坐标系中的位移
         │
         ▼
相机坐标系下的 MANO 序列 + 接触锚点
```

[只有视频](docs/workbench.md#视频手物接触)时可以预测接触、稳定抓握。[物体防滑](docs/interaction-datasets.md)还需要图中的标定数据。这条路径用 RTMPose 辅助定位手腕，手指姿态由三维预测引导。

## 如何理解评测结果

以 FreiHAND 的 3,960 张图片为例，固定 Graphormer 增强预测，直接拟合网格和仅用 21 个关节拟合，顶点相对原预测的平均位移分别为 **0.960 和 1.845 mm**。对齐后相对数据集标注的网格误差分别为 **5.972 和 6.009 mm**。前者衡量保留了多少原始几何，后者衡量与参考标注有多接近。

[同输入配对结果](docs/benchmark.md#paired-conversion) · [评分协议](docs/evaluation.md#中文速查) · [复现实验](benchmarks/README.md)

## 贡献者

- **dumyy** — 2020 年创建 Manoify，主导项目设计、研究方向和实验评估。
- **OpenAI Codex** — AI 编程助手，协助实现拟合与可视化工具、运行实验、编写文档和技术报告。

## 许可与致谢

拟合思路来自 [SMPLify](https://smplify.is.tue.mpg.de/) 和 [SMPLify-X](https://github.com/vchoutas/smplify-x)。本项目独立实现求解器，通过另行安装的 smplx 使用 MANO。代码和自制示例使用 [MIT 许可](LICENSE)。外部模型、数据及依赖各自适用原许可。
