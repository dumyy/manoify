# Manoify — A Unified MANO Fitting and Hand Annotation Framework

[English](README.md) · [技术报告 PDF](docs/paper/Manoify.pdf) · [可视化](docs/visualizations/README.zh-CN.md) · [工程架构](ARCHITECTURE.zh-CN.md) · [拟合指南](docs/fitting.zh-CN.md) · [工作台](docs/workbench.md) · [评测](docs/benchmark.md) · [版本](CHANGELOG.md)

Manoify 将手部观测转换为可编辑的 MANO 标注。可以直接导入关节或网格，用[预测模型](docs/predictors.md#中文使用)处理图片和视频，也可以直接回放已有 MANO 参数。

![二维点、三维关节、同拓扑网格及带锚点的异拓扑表面进入拟合。原生参数也可直接回放。](docs/assets/manoify.png)

**从单帧到序列。** 同步标定的 MANO 网格可以跨视角融合，同一只手的连续帧可以共享手型。原生视频预测可保留原姿态，或加入三维关节软约束、时序优化和可选的自穿插修正。

[工作台示例](docs/visualizations/README.zh-CN.md) · [方法与实验全文](docs/paper/Manoify.md) · [参考文献](docs/paper/references.bib)

## 快速试跑

建议使用独立的 Python 3.11 虚拟环境，在仓库根目录选择一条路径。只想看照片效果时直接从第三行开始。

| 想做什么 | 自备文件 | 入口 |
| --- | --- | --- |
| 检查安装，试跑合成骨架 | 无 | 下方 CPU 示例 |
| 从关键点生成可编辑网格 | 授权的右手 MANO | [载入二维点示例](docs/start.md#中文步骤) |
| 从照片拟合并导出 | MANO 和一张照片 | [配置 RTMPose](#本地标注工作台) |

**免权重示例**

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

![工作台旋转拟合后的右手，切换线框，对比 FreiHAND 原图与网格叠加效果，再回放拟合过程](docs/assets/workbench.gif)

[查看静态图](docs/assets/workbench.png) · [多视角演示](docs/visualizations/README.zh-CN.md#同步机位与时序) · [抓握演示](docs/visualizations/README.zh-CN.md#手物接触)

图中**右手掌心朝向相机，拇指在画面右侧**。工作台从 RGB 照片提取 RTMPose 的 21 个关键点，再拟合 MANO。可以回放迭代过程、旋转网格检查拇指，或导出标注。[查看图片来源、示例库配置和 DexYCB 实例](docs/visualizations/README.zh-CN.md)。

将从 [MANO 官网](https://mano.is.tue.mpg.de/) 获得的可信 `MANO_RIGHT.pkl` 放在 `models/`。拟合左手需另备 `MANO_LEFT.pkl`。下方命令会从 OpenMMLab 下载 RTMPose Hand5，并校验文件。已有权重或暂时离线时见[首次使用](docs/start.md#中文步骤)。

```bash
python -m pip install ".[workbench]"
manoify models use mano ./models
manoify models install rtmpose
manoify models check mano rtmpose --side right
manoify-workbench --open
```

选择「导入」，打开右手照片，框住手腕和所有指尖，点「开始拟合」。通过「导出 → JSON」保存可编辑标注。要试用动图中的掌心示例，请按[示例库说明](docs/visualizations/README.zh-CN.md)登记自己下载的 FreiHAND 评测压缩包。工作台也提供英文界面，启动时加 `--lang en`。

- **视频**　跟踪单手。HaMeR、WiLoR 及其 AnyHand 版本提供腕相对三维姿态。RTMPose 提供二维观测，用于重投影拟合和腕部平移估计。两条路径都可选共享手型和时序优化。
- **设备**　工作台优先使用 CUDA，启动前设置 `MANOIFY_DEVICE=cpu` 可强制使用 CPU。右侧「检查」显示各阶段设备，详见[配置说明](docs/workbench.md#计算设备)。
- **手物交互**　[查看接触预测与锚点](docs/visualizations/README.zh-CN.md#手物接触)。物体坐标系下的防滑还需要相机内参、物体距离场和同步物体位姿。

## 如何理解评测结果

在源码根目录运行 `python -m benchmarks.report --out runs/report.json`，即可从随附的误差记录复算报告主表，无需下载模型或数据集。从原图重跑预测仍需另行准备[模型与数据](THIRD_PARTY_NOTICES.md)。

以 FreiHAND 的 3,960 张图片为例，固定 Graphormer 增强预测，直接拟合网格和仅用 21 个关节拟合，顶点相对原预测的平均位移分别为 **0.960 和 1.845 mm**。对齐后相对数据集标注的网格误差分别为 **5.972 和 6.009 mm**。前者衡量保留了多少原始几何，后者衡量与参考标注有多接近。

[同输入配对结果](docs/benchmark.md#paired-conversion) · [评分协议](docs/evaluation.md#中文速查) · [复现实验](benchmarks/README.md)

## 贡献者

- **dumyy** — 2020 年创建 Manoify，主导项目设计、研究方向和实验评估。
- **OpenAI Codex** — AI 编程助手，协助实现拟合与可视化工具、运行实验、编写文档和技术报告。

## 许可与致谢

拟合思路来自 [SMPLify](https://smplify.is.tue.mpg.de/) 和 [SMPLify-X](https://github.com/vchoutas/smplify-x)。本项目独立实现求解器，通过另行安装的 smplx 使用 MANO。代码和自制示例使用 [MIT 许可](LICENSE)。外部模型、数据及依赖各自适用原许可。[工作台演示中的数据集图像](docs/visualizations/README.zh-CN.md#图像来源)沿用原数据条款。

[第三方声明](THIRD_PARTY_NOTICES.md) · [引用](CITATION.cff) · [贡献指南](CONTRIBUTING.md)
