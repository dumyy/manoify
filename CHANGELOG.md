# Manoify changes

## Unreleased · 当前源码

- The local workbench supports native MANO video, optional contact inference and calibrated object tracks. [Device selection](docs/workbench.md#计算设备) applies to the workbench. The library and CLI keep their own defaults.
- The [fitting guide](docs/fitting.md) covers Python and CLI examples. Workbench file exchange, local paths and media handling now live in separate modules. The MANO45 format is unchanged.
- 源码新增原生三维视频、可选接触预测和标定物体轨迹。工作台优先使用 CUDA。详见[拟合指南](docs/fitting.zh-CN.md)和[工作台说明](docs/workbench.md)。以下记录描述已归档的本地候选版。

## 0.9.0rc1

Local release candidate · [中文说明](#中文说明)

- Native HaMeR and WiLoR parameters follow a direct MANO45 replay path. The same predictors can use separate [AnyHand inference exports](docs/predictors.md#anyhand-rgb-checkpoints).
- The native CUDA loader now moves device constants embedded in CPU traces. CPU remains the default.
- Single-image predictors cover native MANO, registered meshes, 3D joints and 2D landmarks. The [workbench](docs/workbench.md) supports video tracking, shared shape, temporal fitting and review.
- [Benchmark notes](docs/benchmark.md) separate upstream accuracy, conversion displacement and optional refinement. The two local AnyHand runs fell short of the published FreiHAND accuracy.

## Installation

Use standalone CPython 3.11.16 for the tested Windows setup. On one Windows host, ONNX Runtime 1.32.0 crashed on import in an environment created with Miniconda Python 3.11.5 even though `pip check` passed. The same binaries loaded with standalone CPython. For a source checkout see [the quick start](README.md#start-here). For a wheel, run these commands in its directory outside the checkout.

```text
python -m pip install "./manoify-0.9.0rc1-py3-none-any.whl[workbench]"
python -m pip check
python -c "import torch, cv2, onnxruntime, av"
python -m manoify.examples.compare --out runs/comparison
manoify-workbench --open
```

The skeleton example runs without weights. Mesh generation needs licensed MANO files. Image and video workflows require additional local models. The software archives exclude weights, datasets and private experiment material.

## 中文说明

本地候选版 0.9.0rc1 支持原生 MANO 参数直通回放、网格和关节拟合，以及视频跟踪、共享手型与时序复核。HaMeR 和 WiLoR 复用现有接口切换 AnyHand 推理图。本版修复了 CPU 导出图在 CUDA 加载时的设备常量问题。

建议用 Python 3.11。源码安装见[中文指南](README.zh-CN.md)，wheel 安装可用上方命令。免权重示例生成骨架对比图。生成网格需另备获授权的 MANO 文件，图像和视频还需相应预测器。评测详见[配对结果](docs/benchmark.md#anyhand-rgb-checkpoints)，两组 AnyHand 本地实测均未达到论文精度。
