# Manoify 本地工作台

[项目首页](../README.zh-CN.md) · [工作台图解](visualizations/README.zh-CN.md) · [视频处理架构](../ARCHITECTURE.zh-CN.md#工作台怎样处理视频) · [技术报告](paper/Manoify.pdf)

## 安装与启动

Windows 本地验收使用独立 CPython 3.11.16。实测在一台机器上，由 Miniconda 3.11.5 创建的环境可通过 `pip check`，但单独导入 ONNX Runtime 1.32.0 时进程出现访问冲突。安装后请用下方导入命令确认运行库可用。遇到相同故障时，换独立 CPython 3.11.16 重新创建虚拟环境。

建议先用 Python 3.11 创建独立虚拟环境。从源码根目录或 wheel 所在目录运行 `python -m venv .venv`。Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活，macOS 或 Linux 用 `source .venv/bin/activate`。也可直接使用虚拟环境目录中的 python 和 manoify-workbench。

**只想先看效果**　不需要模型文件。下方每组命令的最后一步是可选的简化骨架演示。运行后查看 `runs/comparison/fit/hand-0000.png` 和 `runs/comparison/report.json`。工作台生成手部网格需要另行取得 [MANO 模型](https://mano.is.tue.mpg.de/)。

**源码安装**

```text
python -m pip install ".[workbench]"
python -m pip check
python -c "import torch, cv2, onnxruntime, av"
python examples/compare.py --out runs/comparison
```

**wheel 安装**　请在源码目录以外运行，避免同名目录遮住已安装的示例模块。

```text
python -m pip install "./manoify-0.9.0rc2-py3-none-any.whl[workbench]"
python -m pip check
python -c "import torch, cv2, onnxruntime, av"
python -m manoify.examples.compare --out runs/comparison
```

**首次配置**　将 `./models` 替换为授权模型目录。首次使用只需登记一次。源码和安装后的命令共享登记记录。

```bash
manoify models use mano ./models
manoify models check mano --side right
manoify-workbench --open
```

在「导入」里点「载入二维点示例」，再点「开始拟合」。导入自己的照片前运行 `manoify models install rtmpose` 并重启。更多路径见[首次使用](start.md#中文步骤)。

工作台默认仅监听本机 `127.0.0.1:8813`。源码入口支持 `python workbench/server.py --open`。英文界面在同一地址加 `?lang=en`，也可在启动时加 `--lang en`。端口冲突可用 `--port` 自定义。下列环境变量优先于登记记录。修改后重启。启动工作台本身不下载权重。

**示例库**　未准备的示例也有入口。点击侧栏带空心圆的图标，或从「导入」打开「示例库」，可查看缺少的模型、示例文件和配置命令。文件路径相对于 `MANOIFY_LOCAL` 指向的目录。电钻、夹具需要左手 MANO，罐头、布丁盒和掌心照片需要右手 MANO。导入自己的视频无需下载示例数据。

| 变量 | 用途 |
| --- | --- |
| MANO_DIR | 工作台拟合所需的授权目录，按手别提供 MANO_RIGHT.pkl 或 MANO_LEFT.pkl |
| RTM_HAND | 照片和视频选择二维路径时使用 RTMPose Hand5 的 256×256 输入、双 SimCC 输出模型。支持 ONNX 文件或包含 end2end.onnx 的 ZIP |
| MANOIFY_HAMER、MANOIFY_WILOR | [准备好的 TorchScript](predictors.md#中文使用)。照片支持右手，视频支持左右手。与 WILOR_HAND 手框检测器分别配置 |
| MANOIFY_ANYHAND_HAMER、MANOIFY_ANYHAND_WILOR | 可选的 AnyHand 权重版本。视频按相应架构加载，使用输出手指旋转矩阵、全局旋转矩阵和手型的 TorchScript 文件 |
| MANOIFY_DEVICE | 工作台全局设备。默认 auto 优先 CUDA，也可指定 cpu 或 cuda。全局 cpu 强制所有模型使用 CPU |
| MANOIFY_DETECT_DEVICE、MANOIFY_PHOTO_DEVICE、MANOIFY_VIDEO_DEVICE | 分别配置 WiLoR 检测、单图三维网络、原生视频网络。可选 auto、cpu、cuda，未设置时沿用全局值 |
| MANOIFY_RTM_DEVICE、MANOIFY_TACTOHAND_DEVICE | 分别配置 RTMPose 和 TactoHand，取值同上。前者同时影响二维拟合与抓握时的腕部关键点 |
| MANOIFY_A2J | [A2J-Transformer+](predictors.md#independent-3d-joints)，HO3D v2 右手 RGB 权重导出的 TorchScript。框紧整只手，内参以原图为准，可留空估计。叠加显示原始关节及拟合关节的投影，导出三维点、估深标识与内参 |
| MANOIFY_MOBRECON、MANOIFY_GRAPHORMER | 单图三维网格转 MANO。使用准备好的 .torchscript 文件 |
| MEDIAPIPE_HAND | 可选的 Hand Landmarker .task 文件，另装 mediapipe。只用于候选框、手别和跟踪 |
| WILOR_HAND | 可选的 WiLoR 左右手检测器 TorchScript。另装 ultralytics 后在源码根目录运行 `python workbench/prepare_detector.py --weights detector.pt --output wilor.torchscript` 转换可信权重。wheel 用户在源码目录外将 `workbench/prepare_detector.py` 换成 `-m manoify.workbench.prepare_detector` |
| MANO_PRIOR | 可选的 N×45 右手姿态偏移数组，单位为弧度，保存为无 pickle 的 NPY，用于自碰撞精修和三阶段对照 |

PowerShell 可用 `$env:MANO_DIR = "C:\models\mano"`，bash 可用 `export MANO_DIR="$HOME/models/mano"`。其他变量同理。没有 MANO 授权时可先运行[核心库的合成示例](../README.zh-CN.md)，工作台的网格拟合需要对应模型。真实照片、视频、标定、接触回放及先验均不随包分发。没有本机示例时会直接打开导入框。

### 计算设备

工作台默认使用 `auto`。MANO 在启动时按 PyTorch 的 CUDA 可用性选择设备，求解过程中保持不变。各网络独立执行，自动模式遇到 CUDA 显存不足会在 CPU 上重试该网络。显式指定 `cuda` 时，设备不可用或显存不足会报错。仅使用 CPU 时，在 PowerShell 中运行 `$env:MANOIFY_DEVICE = "cpu"` 后重启。要恢复自动模式，设为 `"auto"`。例如只让接触网络使用 CPU，可在全局 auto 下设置 `$env:MANOIFY_TACTOHAND_DEVICE = "cpu"`。

RTMPose 需要 ONNX Runtime 的 CUDAExecutionProvider 才能使用 GPU。默认安装包含 CPU 版 ONNX Runtime，自动模式下该阶段可以单独使用 CPU。TactoHand 由独立的推理环境选择设备。MediaPipe 检测、视频解码、裁剪和部分几何计算仍使用 CPU。

页脚显示 MANO 设备。完成计算后，右侧「检查」列出本次结果涉及的模型设备，RTMPose 按会话首选执行提供程序显示，TactoHand 读取子进程输出。缓存项标记原计算设备。已保存的抓握示例只显示回放解码，点击「换方案」重算后可查看推理设备。

## 从输入到标注

![旋转右手网格、切换线框、对比照片叠加并回放拟合](assets/workbench.gif)

打开「示例库 → 单张照片 → 掌心 · 展开」，点击「正视」即可回到[动图的起始视角](assets/workbench.png)。没有示例缓存时，点击「导入」选择 RGB 照片，核对手别和手框，选择 RTMPose 开始拟合。详见[示例与数据来源](visualizations/README.zh-CN.md)。

1. **导入**。先下载导入框中的[二维点示例](../examples/hand.json)，也可用[三维示例](../examples/hand3d.json)。JSON 和 NPZ 支持 points 或 joints_2d、joints_3d、mano_vertices。二维点用像素和 camera 数组 [fx, fy, cx, cy]。三维单位为 m 或 mm。21 点按腕、拇、食、中、环、小的顺序，每指从近到远。置信度可放在最后一列，无效点使用零坐标和零置信度。OBJ 必须按 MANO 的 778 个顶点顺序排列。异拓扑表面和其他骨架请用[核心库适配接口](fitting.zh-CN.md#统一输入接口)。
2. **照片与视频**。选择一只手，核对手别和框。未配置检测器可手动框选，视频固定框需要覆盖整个动作。自动模式可用首帧框指定目标。每次最多上传 128 MiB，视频支持可解码的 MP4、MOV、WebM，每 1 到 120 帧采样一次，最多采样 256 帧。缺少内参时估算焦距和光心，单目深度及尺度仅供参考。
3. **拟合与检查**。二维视频可选逐帧、共享手型、共享手型加时序优化。检查投影、三维朝向、相机、几何违规和自穿插。修点后重拟合视频会重新求解序列。多视角网格输入按观测提供 camera_id、sync_id 和 camera_to_world 旋转矩阵。融合以腕为原点，世界轴方向与绝对世界位置分开解释。
4. **原片对照**。仅原视频任务支持。源帧号从 0 开始。连续插值按源时间在相邻成功帧间插值，间隔最多两倍采样步长，超过时保持上次拟合，片尾同理。保持模式一直沿用上次拟合。首个有效帧前只显示原片。上排标记观测状态，下排标记插值或保持。保持帧可能落后于实际动作。两种预览均不可作为新观测编辑。阶段对照的精修只用于比较。
5. **导出**。JSON、NPZ 保存有效拟合帧、帧号和 MANO 参数，可重新导入回放。OBJ 只输出当前网格，单位为米。MP4 是按源帧顺序渲染的静音检查视频，需 PyAV 支持 libx264。视频标注跟随页面语言，中文需要微软雅黑、苹方、文泉驿正黑或 Noto Sans CJK 字体。英文页面使用 `?lang=en`。无可靠时间戳时按帧率估算。预览帧不进入标注或统计。
6. **保存工作**。服务只在内存保留最近五项作业。切换任务或关闭服务前先导出。参数文件不含原视频、照片、各相机画面或编辑历史。再次制作原片对照需要原视频重新拟合。

## 视频姿态与拟合

导入视频后分别选择跟踪方式和「视频姿态来源」。例如用 WiLoR 检测框、HaMeR 预测姿态。可用「换方案」重新选择模型或优化方式。先导出要保留的手动修改。服务只缓存最近一批原生旋转和手型，模型文件和输入裁剪一致时可以跳过网络前向，检测与跟踪仍会运行。

原生视频支持 HaMeR、WiLoR 及各自的 AnyHand 版本。左手按整段手别镜像裁剪，预测后把旋转还原到左手。所有三维模式都直接使用网络输出，不依赖 RTM_HAND 或相机内参。少于 3 个有效帧时自动使用原生输出。

| 视频拟合 | 用途 |
| --- | --- |
| 原生输出 · 不拟合 | 直接解码逐帧预测，作为与精修结果比较的起点 |
| 仅三维时序 | 用原生三维关节做软约束，平滑姿态和朝向，保留逐帧手型。缺检时断开时序项 |
| 共享手型 + 时序优化 | 取全段手型参数的逐维中位数，再优化姿态和朝向 |
| 共享手型 + 时序 + 防自穿插 | 原生默认方案。加入表面分离约束，仍需检查穿插帧 |

三维面板的关节偏移衡量当前结果和网络原始预测的距离，不能当作相对真值的误差。原片对照 MP4 并排显示原片、网络输出和当前结果。JSON 和 NPZ 保留源帧号、姿态来源、拟合模式及原始三维关节。普通原生视频采用腕相对坐标，`coordinate_frame=wrist_relative`，`translation_m` 为零。标定物体模式可以额外估计整手位移。手调二维点仍需选择 RTMPose。

## 视频手物接触

![DexYCB 电钻从桌面被拿起，三维视图旋转展示接触区域和防滑锚点](assets/grasp.gif)

动图在[源帧 39](assets/grasp.png)暂停回放，旋转三维视图展示标定电钻、手部网格和 4 个防滑锚点。右侧显示相对网络预测的关节偏移。时间轴从 1 计数，对应第 40 个有效帧。

本地备有抓握示例时，打开「示例库 → 手物回放 / DexYCB」选择物体。也可以在「手物回放」标题旁切换。回放从锁定区间中间开始，可切换手物特写与全画幅、旋转网格、查看锚点和导出参数。特写由手和物体的投影范围裁出，展示范围与模型检测框有区别。时间轴只播放有效拟合帧。手部姿态来自 HaMeR，物体模型与逐帧位姿来自数据集，接触点由 TactoHand 和联合拟合确定。

「重新载入」恢复已保存的回放。配有原片、物体数据与预测模型时，点「换方案」从当前示例原片重算。「视频姿态来源」列出本机可用模型，「视频拟合」列出该模型支持的方法。「物体处理」可选择仅拟合手部、显示标定物体与轨迹、联合防滑。防滑需要 TactoHand 和共享手型的时序拟合。原生三维接入物体时，RTMPose 用于初始化腕部平移。示例库中的「电钻抓握 · 重新拟合」也打开此选择界面。重算不会覆盖示例。

本地缩略图和回放文件位于 `$MANOIFY_LOCAL/workbench/grasps/`。罐头、布丁盒、夹具的原片和标定包使用同目录的 `<key>.mp4` 和 `<key>.object.npz`，key 分别为 `tuna`、`pudding`、`clamp`。电钻沿用 `workbench/grasp.mp4` 和 `MANOIFY_SAMPLE_OBJECT`。素材未随安装包分发。重新导出的标注不包含原片。

本版验证范围为单只手与一个已标定刚体，数据准备见[交互数据集选择](interaction-datasets.md)。工作台接收原视频与物体 NPZ，数据集原始目录需先转换。

导入原视频，需要稳定抓握时选择含共享手型和时序的方案，检查跟踪的手别。拟合后在右侧「检查 → 手物接触」中选择模式，点击「分析接触」。一次处理一只手。结果可以旋转、逐帧检查、定位抓握、调整参数和导出。点击「返回分析前」回到原拟合，可复用本次预测切换模式。先导出要保留的修改。

**按输入选择**　普通 RGB 视频可直接用「隐式刚体」查看局部抓握。已知物体几何、相机内参和逐帧位姿时可选择「显示物体」或「物体防滑」。原生三维路径需要配置 RTMPose 来估计腕部平移初值。它会使用原视频的跟踪框，固定三维关节，以鲁棒透视拟合估计平移。缺少有效定位时，在同一连续跟踪段内插值或沿用最近的有效位置。整段都缺少定位时会提示失败。完成分析后可分别开关物体或刚体、抓握点、轨迹与热图。绿点标出约束使用的手部顶点，透过表面也可见。

**本地示例**　同时配置示例原片、跟踪器、RTMPose、TactoHand 与匹配的 MANOIFY_SAMPLE_OBJECT 后，选择「示例库 → 电钻抓握 · 重新拟合」可配置标定防滑流程。有回放缓存时，启动地址加 `#grasp/drill` 直接打开电钻回放。

| 模式 | 输入与效果 |
| --- | --- |
| 只预测接触 | 输入原片。在已有 MANO 表面显示 778 个顶点的接触概率，保留原姿态 |
| 抓握稳定 | 仅视频。多指持续接触时，软约束选中顶点的两两距离接近片段中位数。二维路径只更新区间内的手指姿态。原生路径从网络初值重新求解整段姿态和旋转，保留三维软约束。无法测量整手相对物体的滑动 |
| 隐式刚体 | 只用手部网格和接触概率。每个持续抓握段至少需要 3 个非共线锚点。青线显示该段的刚体估计，输入为原生 MANO 时轨迹相对手腕。无法从这些点确定物体外形或绝对位姿 |
| 显示物体 | 从对应视频的 NPZ 载入网格或距离场、同步位姿和内参。只转换相机参数和手部平移，保留手指姿态，无需 TactoHand |
| 物体防滑 | 另选物体 NPZ。根据相机内参修正初值，加入表面贴合、防穿入、腕部运动和物体坐标系内的防滑约束。固定手型，优化姿态与腕部变换。即使未锁定锚点，也可能做表面贴合 |

**标定物体与原生三维手姿**　选择「共享手型」或「共享手型 + 防自穿插」的三维时序结果，再选择「物体防滑」并点击「三维联合拟合」。沿腕部射线搜索深度，用接触概率、物体距离场与连续抓握段的物体系腕位确定初值。优化中只对三维姿态施加腕相对关节软约束，结合时序、自穿插和物体约束同步更新平移、旋转和手指。二维点不参与手指和旋转的损失。物体位姿固定。手与物体必须处于同一相机坐标系，无法从这条流程推断未知物体。接触、穿透和姿态精度之间存在取舍，尤其要复核遮挡和换抓时的结果。

附加物体后，`coordinate_frame=camera`，`translation_m`、`joints_m` 和 `vertices_m` 采用相机坐标。原始观测 `joints_3d` 保留腕相对坐标并标记 `observation_frame=wrist_relative`，面板按腕对齐计算三维偏移。导出的 `camera` 逐帧对应裁剪图，结合 `source_to_crop` 可以还原原片内参。

热图使用所选手的预测，低可见性时显示原表面。橙色区间代表候选接触，绿色代表锁定。帧号从原视频 0 开始。当前默认模型约每秒预测 10 次，间隙沿用最近一次预测，面板另列预测源帧。接触信号来自模型，可能受遮挡、左右手混淆或多人同侧手影响。至少三指连续获得支持且接触区域重叠率达到 0.8 才考虑稳定抓握。物体防滑进一步要求观测间物体中心移动至少 5 mm 才开始锁定，稳定后允许停住。缺帧会拆开区间。请对照原片复核软物体、滚动、滑动、放手和换抓等动作。检查自穿插与重投影误差，必要时退回原拟合。

**本地配置**　将 `MANOIFY_TACTOHAND` 设为专用目录，准备下列文件并重启工作台。该功能通过独立进程对完整视频运行推理，工作台其余功能可独立运行。使用者自行准备可信的[上游代码](https://github.com/BeingBeyond/Tactohand)与[对应权重](https://huggingface.co/zhenqis123/TactoHand)，确保 ffprobe 可在 PATH 找到。

```text
<MANOIFY_TACTOHAND>/
  repo/training/infer_tactohand.py    官方完整源码位于 repo/
  infer/Scripts/python.exe           上游独立环境，Linux 或 macOS 用 infer/bin/python
  tactohand.yaml                     与检查点匹配的推理配置
  network.ckpt                       官方模型检查点
```

依照上游使用说明在 infer 环境安装推理依赖。设备设置见[计算设备](#计算设备)。重复分析同一个拟合作业可复用内存中的推理结果。

**物体数据**　单个刚体，固定相机内参。提供无 pickle 的 NPZ，解压后不超过 96 MiB。视频经裁剪或转码后要重新核对轨迹、内参和摘要。示例可用 `MANOIFY_SAMPLE_OBJECT` 预先配置与本机示例视频匹配的文件。

| 字段 | 约定 |
| --- | --- |
| video_sha256 | `hashlib.sha256(video_path.read_bytes()).hexdigest()` 字符串标量 |
| camera | 原片像素 [fx, fy, cx, cy] |
| object_to_camera | [原片总帧数, 4, 4]，列向量齐次变换，每个源帧一项。平移为米，相机坐标右、下、前 |
| sdf_m | [Z, Y, X] 米制有符号距离场，内部为负，外部为正 |
| bounds_m | [2, 3]，网格首末采样点在物体局部系的 xyz，单位米 |
| object_vertices_m | 仅显示物体时可用此项及 object_faces 代替距离场和边界。物体系 [V, 3] 顶点，单位米，最多 5000 个顶点 |
| object_faces | 从 0 开始的三角形索引 [F, 3]，最多 30000 个面 |

物体防滑使用原分辨率的距离场。显示网格从其零等值面提取，极薄结构可能简化或退为点云。若无法提供标定位姿，单独的物体网格没有对齐依据。

**结果文件**　JSON 和 NPZ 追加 `interaction_mode`（map、stable、implicit、object）、`interaction_source`（去重的预测源帧）、`interaction_visibility`（每次预测的手可见性）、`interaction_probability`（每次预测的 778 个接触概率）、`interaction_anchors`（每个有效拟合帧从拇到小指的顶点编号，−1 表示未锁定）。回读用源帧号匹配最近一次预测。参数手调保留原预测和当时采用的锚点，重拟合清除接触结果。标定结果保存物体显示网格和每个有效帧的 object_to_camera，回读可直接查看。重新拟合仍需视频原片，重新求解物体防滑还需要原始距离场。

隐式刚体仅在有效区间导出 `grip_frame_ids`、`grip_segment` 和 `grip_to_input`。每段的参考点由该段抓握点对齐后取均值得到，以质心为原点。4×4 变换指向当前标注坐标系，平移单位米。不同段的局部轴向不保证一致。回读和手调时从手部网格和锚点重新计算。MP4 原片对照检查手部几何，交互热图在工作台查看。
