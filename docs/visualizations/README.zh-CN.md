# Manoify 可视化指南

[English](README.md) · [项目首页](../../README.zh-CN.md) · [十页技术报告](../paper/Manoify.pdf) · [方法与实验](../paper/Manoify.md) · [参考文献](../paper/references.bib)

## 在工作台里打开示例

三段动图均录自本地[工作台](../../workbench/)。为了看清操作，回放时抽取了部分帧，并在关键位置暂停。动图时长不代表模型推理耗时。按[安装说明](../workbench.md#安装与启动)配置授权模型，在源码根目录运行 `python workbench/server.py --open`。在同一工作台的「示例库」中可以打开已准备的示例，或展开待配置项查看所需资源。

| 操作 | 计算内容 | 输入 |
| --- | --- | --- |
| 示例库 → 掌心 · 展开 | 从照片重新预测关键点并拟合 | FreiHAND RGB、相机内参、RTMPose、右手 MANO |
| 示例库 → 多视角序列 | 读取已有 HaMeR 预测，重新融合并拟合 | 同步照片、机位标定和注册网格 |
| 示例库 → 手物回放 → 电钻 | 解码已保存的抓握结果 | DexYCB 手物特写、标注和标定物体 |
| 示例库 → 电钻抓握 · 重新拟合 | 选择姿态来源与时序方案，从原片重算 | 视频、跟踪器、姿态模型，联合防滑还需接触模型和物体数据 |

按照[照片安装步骤](../../README.zh-CN.md#本地标注工作台)配置右手 MANO 和 RTMPose。导入自己的照片无需示例数据。要试用首页动图中的掌心示例，从 [FreiHAND 官网](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)取得含 `evaluation_K.json` 和 `evaluation/rgb/` 的评测 ZIP，替换下面的路径。

```bash
manoify models use freihand ./FreiHAND_pub_v2_eval.zip
manoify models check mano rtmpose freihand --side right
manoify-workbench --open
```

工作台直接读取四张照片及对应内参，默认打开掌心。无需解压，也无需预先计算关键点。`manoify models forget freihand` 可以取消登记，原包保留。

DexYCB 回放和多视角需要另备预处理数据。以 `MANOIFY_LOCAL` 为根目录，同步序列读取 `metric/scale41/s07_01/`，电钻回放读取 `workbench/grasps/drill.npz` 和同名缩略图。参见[同步输入](../../workbench/engine.py)与[抓握数据](../workbench.md#视频手物接触)。

## 单帧标注

![旋转掌心、切换线框、拖动分隔线对比照片与网格，再回放拟合过程](../assets/workbench.gif)

选择「掌心 · 展开」，完成后点击「正视」。照片为 FreiHAND `00000768`，右手的拇指在画面右侧。拖动网格并打开「线框」，检查手指弯曲。点击照片下的「网格」，再打开「对比」，拖动分隔线核对轮廓。下方时间轴可以回放 Adam 的 180 步拟合。

[最终读数 0.72 px](../assets/workbench.png) 是对 224 × 224 原始照片计算的平均重投影残差，参照的是 RTMPose 观测。动图录自配置了全部示例的 RTX 3080 工作台。缺少资源时，同一个工作台会显示配置步骤。不同设备上数值可能有差别。旧的 256 × 256 本地缓存会同步缩放内参。

## 同步机位与时序

![旋转标定相机阵列，切换同步机位，再回放融合后的手部网格](../assets/rig.gif)

「多视角序列」打开 DexYCB `20200928_155212`，也可在启动地址后加 `#rig`。动图从 16 个时刻中的第 9 个开始，对应[源帧 54](../assets/rig.png)。该帧有 7 个机位提供输入。点击机位编号切换原图，点击「相机」切换视锥和网格特写。0.23 mm 衡量相对融合网格的残差。场景借用参考腕位置展示相机布局。

## 手物接触

![手拿起电钻后，三维视图旋转展示接触热图和四个防滑锚点](../assets/grasp.gif)

选「电钻」或在启动地址后加 `#grasp/drill`。动图在 57 个有效帧中的第 40 个暂停，旋转三维视图，对应[源帧 39](../assets/grasp.png)。手部姿态来自 HaMeR，物体几何与逐帧位姿来自标定数据。暖色表示 TactoHand 的接触预测，4 个绿点是防滑约束使用的锚点。2.41 mm 表示手部关节相对原预测的腕对齐偏移。要从视频重算，点击「换方案」。[查看手物数据要求](../interaction-datasets.md)。

## 论文中的配对实验

技术报告记录的是 0.9.0.dev1 研究版本。下图来自报告的 Mesh Graphormer 实验，比较使用同一源网格的 778 个顶点拟合与只用回归出的 21 个关节拟合。三个工作台示例使用各自的输入和指标。

![两个 FreiHAND 样本的关节、源网格以及两种拟合的顶点位移](../paper/qualitative.png)

**热图与参考误差要分开看。** 颜色越暖，说明对齐手腕后该顶点离原始预测越远。B 中关节拟合的平均位移为 2.036 mm，网格拟合只有 0.985 mm。但做相似变换对齐后，关节拟合反而更接近数据集参考标注，误差分别为 4.790 和 5.077 mm。前者衡量对原预测的保真度，后者衡量与标注的吻合程度。

## FreiHAND 的 3,960 组配对结果

![散点横轴为源网格位移差，纵轴为对齐后的参考误差差值](../paper/paired.png)

所有点都在纵轴右侧，说明直接拟合顶点在每个样本上都更接近源网格。横轴下方的 **1,567 个样本**却是关节拟合更接近参考标注。这里的关节由源网格回归，只能检验转换过程。独立关节预测器需要另行评测。[查看配对协议](../benchmark.md#paired-conversion)。

### 多视角评测

![DexYCB 标定相机布局和同一序列各帧的关节误差](../paper/multiview.png)

每个时刻融合多个已标定机位提供的同拓扑网格。在 **200 条序列**上，腕对齐 MPJPE 从单机位平均 10.814 mm 降至融合后的 6.877 mm，再加入共享手型和弱时序正则后为 6.712 mm。图中曲线只展示一条序列。这项比较不评价手腕的绝对平移。[查看多视角拟合接口](../fitting.zh-CN.md#同步多视角网格)。

## 图像来源

工作台动图和静态图包含 [FreiHAND](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)（Zimmermann 等，ICCV 2019，仅限非商业研究）及 [DexYCB](https://dex-ycb.github.io/)（Chao 等，CVPR 2021，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)）图像。工作台显示了裁剪、关键点、预测网格和接触信息。数据集图像适用原作者条款，仓库的 MIT 许可不覆盖这些素材。[完整引用](../paper/references.bib)。
