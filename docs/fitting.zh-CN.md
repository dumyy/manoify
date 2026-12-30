# 拟合与转换指南

[项目首页](../README.zh-CN.md) · [English](fitting.md) · [工作台](workbench.md) · [评测](evaluation.md#中文速查) · [工程架构](../ARCHITECTURE.zh-CN.md) · [可视化示例](visualizations/README.zh-CN.md) · [拟合公式](paper/Manoify.pdf)

在源码根目录运行示例。已有观测时可直接传入 Python 或 CLI。要从图像获取预测，先按[预测器指南](predictors.md#中文使用)准备模型。

[准备 MANO](#使用-mano) · [自动路由](#统一输入接口) · [观测权重](#可选观测权重) · [多视角](#同步多视角网格) · [异拓扑](#异拓扑网格转-mano) · [同拓扑](#从同拓扑网格恢复参数) · [三维关节](#直接拟合三维关节) · [二维关节](#透视拟合二维关键点)

## 使用 MANO

先阅读 [MANO 授权条款](https://mano.is.tuebingen.mpg.de/license.html)和 [smplx 许可](https://github.com/vchoutas/smplx/blob/main/LICENSE)，从[项目主页](https://mano.is.tue.mpg.de/)自行取得模型。加载模型涉及 pickle 反序列化，只使用可信来源的文件。

```bash
python -m pip install ".[mano]"
python -m manoify examples/hand3d.json --mano models/MANO_RIGHT.pkl --out runs/mesh --preview --obj
```

左手使用 `MANO_LEFT.pkl`，输入的 `side` 也改为 `left`。三维拟合保留输入坐标系，二维拟合使用相机坐标系，关节和网格均以米输出。适配器能读取旧文件中的 Chumpy 常量和索引视图。

## 统一输入接口

先按[预测器输出](predictors.md#中文使用)确认观测类型。二维点需要相机内参，异拓扑网格需要三角面和 21 个关节锚点，同步多视角融合要求同拓扑网格。已有兼容 MANO45 参数时可以跳过拟合。

### 自动选择拟合方式

```python
import json
from pathlib import Path
import manoify

model = manoify.Mano("models/MANO_RIGHT.pkl", pose_dim=45)
data = json.loads(Path("examples/hand3d.json").read_text())
result = manoify.fit(data, model=model, mode="auto")
print(result["route"])
```

命令行运行 `python -m manoify examples/hand3d.json --mano models/MANO_RIGHT.pkl --auto --out runs/auto --export-mano45`。查看 `route.json` 了解选用的路径。原有显式调用不变。模型路径由使用者提供。

- `points` 和 `camera` 使用透视拟合，可附带三维引导。`joints_3d` 和 `unit` 默认按腕点开头的 21 点逐帧 LM，异构骨架提供 `joint_map` 或来源名。只有同一只手的多帧三维骨架才在批次上设置单一 `track_id`，这会启用共享手型。批次长度本身不表示时序关联。
- `mano_vertices` 采用同拓扑网格拟合。异拓扑提供 `vertices`、`faces`、`joints_3d` 和 `unit`。本工具导出的 `manoify.mano45.v1` 直接用原生 45 维模型回放，不再优化。
- 来源有歧义时用 `source=`、JSON 的 `source` 或 `--source` 明确指定。HaMeR 和 WiLoR 的 `pred_vertices` 需要声明来源。UmeTrack 要显式指定 `umetrack`。自动选择不推断单位、手别、镜像或相机。

### 可选观测权重

传入布尔掩码或 0 到 1 之间的有限数值。0 表示忽略，正数在有效观测内归一化。没有权重时保留原流程。遮挡标签如何映射到权重由调用方决定。

```python
# joints_m 为 [B,21,3]，valid 为 [B,21] 布尔掩码
result = fit(
    {"joints_3d": joints_m, "unit": "m", "weights": valid}, model=model, mode="auto"
)

# 多视角时给每一条输入网格一个分数，例如同一时刻三个机位
data["views"]["weights"] = [1.0, 0.25, 0.0]
result = fit(data, model=model, mode="auto")
```

- 关节的 `weights` 按映射后的 21 点顺序提供，与点末列已有置信度相乘。二维拟合时该字段只作用于像素观测。可选三维引导可以单独用第四列提供置信度。异拓扑输入的权重只作用于关节锚点。零权重点可用零坐标占位，张量也可用 NaN。仍需足够的有效掌部观测用于初始化。
- 单图或独立批次的同拓扑网格使用 `[B,778]` 的 `weights`，保持 MANO 顶点编号。直接调用 `fit_mesh` 时也可传 `weights=`。初始化需要能确定掌面方向的有效顶点。残差只在已观测区域统计，未观测区域的重建质量需单独验证。
- 标定多视角的完整网格使用 `views.weights`，形状为 `[B]`，按原始输入行排列。每时刻归一化，影响几何中位数和联合求解。零权重机位也不参与质量评分。软权重不会重新校准评分模型。多视角融合暂不同时接收逐顶点权重。
- `route.input_rows` 指向原输入行，`route.skipped_rows` 在跳过机位时列出对应行号。空时刻不输出伪观测，按剩余时间计算间隔。全部失效或不满足所选序列模式的最低要求时会报错。普通逐帧模式若没有同步对则沿用有效机位各自的坐标。

JSON 也可使用同名字段，配合 `--auto`。权重只控制观测项，姿态、手型、运动和接触约束沿用各模式原有设置。

### 同步多视角网格

在同一手别的网格批次中增加 `views`。以下四项与输入逐行对应。

```python
data = {
    "mano_vertices": meshes_m,
    "unit": "m",
    "side": "right",
    "views": {
        "hand_id": ["p1-R", "p1-R", "p1-R", "p1-R"],
        "sync_id": [10, 10, 11, 11],
        "camera_id": ["A", "B", "A", "B"],
        "camera_to_world": rotations,  # 4 × 3 × 3
    },
}
out = manoify.fit(data, model=model, mode="auto")
print(out["route"]["input_rows"])  # [[0, 1], [2, 3]]
```

仅提交有效视角，先剔除出画或无手的裁剪。输入须在真实相机轴下，提供从相机到同一个世界坐标系的旋转。按手和同步时刻分组，先减去网格回归腕点，再将顶点旋转至统一方向，对整幅网格取几何中位数，最后拟合 MANO。输出按首次出现的组排序，单视角组也变换到同一腕相对坐标系。位移仅表示拟合偏移，无法恢复世界绝对位置。

缺字段或没有同步视角对时保留逐行输入坐标，`route.reason` 给出原因。非旋转矩阵、重复机位或行数不匹配会报错。完整参数回放和多视角网格属于不同路径。接触精修需另传 `contact_mode` 和 `contact_prior`，仅在适用的 45 维拟合时开启。

#### 多视角序列共享手型

如果这批网格来自同一只手的多个时刻，可显式开启离线联合拟合。

```python
out = manoify.fit(data, model=model, mode="auto", sequence="shape")
```

命令行使用 `--auto --sequence shape`。每批只包含一个 `hand_id`，至少两个不同的 `sync_id`，至少一个时刻有两台相机。缺少这些条件时，显式的共享请求会报错。默认仍逐时刻独立拟合。

先用每时刻融合网格初始化，再对全部有效视角共同优化一套手型和每时刻独立的姿态、旋转。每个时刻总权重相同。手型固定不等于动作平滑，时间顺序不参与正则。输出顺序仍按各组首次出现的位置。`mean_error_mm` 对照该时刻的融合网格，独立标注误差需要另外评估。联合优化需一次载入整段，内存随视角总数增加。

#### 多视角弱平滑与质量评分

对同一只手的连续片段，用 45 维 MANO 和 `sequence="smooth"` 在共享手型的基础上加入弱时序平滑和局部关节角度约束。至少三个同步时刻，按各组首次出现的顺序排列。数值型整数 `sync_id` 可直接用帧号。非连续采样保留原始间隔，字符串 ID 需提供 `data["views"]["time"]`，每个输入视角一个数，同组相同，跨组严格递增。间隔按中位数归一。每段单独拟合，别把切镜或不同动作拼接进同一批。

```python
import json
from pathlib import Path

profile = json.loads(Path("quality-profile.json").read_text(encoding="utf-8"))
out = manoify.fit(
    data, model=model, mode="auto", sequence="smooth", quality_profile=profile
)
review_order = out["estimated_mpvpe_mm"].argsort(descending=True)
```

命令行使用 `--auto --sequence smooth --quality-profile quality-profile.json`，评分写进逐帧 JSON。`quality_profile` 可省略，评分也可配合有时间信息的 `sequence="shape"` 使用。估计值只用于排序，越大越值得复核。它来自初始逐帧网格的机位分歧、覆盖和运动信息，与实际标注误差和 `mean_error_mm` 含义不同。评分不改变拟合，也不写入 MANO45 参数。接触精修仍需单独启用。

校准文件由调用方提供。按 `manoify.temporal.QUALITY_FIELDS` 顺序填写 `fields`，提供 5 维数组 `mean`、`sd`（正数）、`coef` 和标量 `offset`。预测公式为 `exp(offset + ((log1p(features) - mean) / sd) @ coef)`。仅使用针对相应观测、相机覆盖和采样条件验证过的校准参数。包内不含数据集训练权重。

### 显式选择来源

载入一次对应手别的 MANO 模型。输入为上游预测或已有标注，每批只含同一手别。模型推理和手部检测由上游完成。下面的例子可直接使用仓库内的 3D 文件，模型路径替换为自己取得的文件。

```python
import json
from pathlib import Path
import manoify

model = manoify.Mano("models/MANO_RIGHT.pkl", pose_dim=45)
data = json.loads(Path("examples/hand3d.json").read_text())
result = manoify.fit(
    data, source="joints3d", model=model, solver="lm", pca_init_steps=15
)
vertices = result["vertices_m"]  # B × 778 × 3
params = manoify.export_mano45(model, result)
Path("mano45.json").write_text(json.dumps(params, allow_nan=False))
```

| source | 所需输入 | 坐标约定 |
|---|---|---|
| `hamer`、`wilor` | 上游返回字典中的 `pred_vertices`，B × 778 × 3 | 默认米制模型坐标。指定 `frame="crop_camera"` 时加上 `pred_cam_t`（B × 3），仍是裁剪相机坐标 |
| `mediapipe` | 单手 HandLandmarker 结果，或 `hand_world_landmarks`（B × 21 × 3） | 手部局部三维坐标，米，不含全局深度 |
| `mediapipe2d` | `hand_landmarks`（B × 21 × 3）、`image_size` 为 [宽, 高]、`camera` | x、y 乘图像尺寸，忽略相对 z。内参必须对应这张图 |
| `interhand` | 原始 `world_coord` 和 `joint_valid`，单帧或批量 42 点 | 毫米，按手别选右侧前 21 点或左侧后 21 点并重排 |
| `umetrack` | 已解码的 `joints_3d`，20 点或附加掌部点的 21 点，及 `unit` | 原始 UmeTrack 顺序，缺失拇指根处置零权重 |
| `joints2d` | `points`、`camera`，可选 `joints_3d` 引导 | 像素和 B × 4 的 [fx, fy, cx, cy] |
| `joints3d` | `joints_3d`、`unit`，可选 `joint_map` | 米或毫米，重排到腕点开头的 21 点 |
| `mesh` | `mano_vertices`、`unit` | 778 个已知索引的 MANO 顶点 |
| `surface` | `vertices`、`faces`、`joints_3d`、`unit`，可选 `joint_map` | 完整网格，关节锚点与顶点共用坐标系 |

使用 `manoify.fit(prediction, source="hamer", model=model)` 等调用。HaMeR 和 WiLoR 的左手结果要在输入字典中明确 `mirror_x`。从镜像右手裁剪直接得到的原始结果设为 `True`，上游已恢复手别时设为 `False`。镜像在可选的裁剪平移之后执行。未还原原图相机或世界位置。MediaPipe 多手结果需按手别选取后再传入，手别采用模型和输入中显式声明的约定。

统一接口保留求解器的 `pose`、`shape`、`rotation`、`translation_m`、`joints_m` 和诊断，另返回 `vertices_m`。姿态维度由模型决定。交换文件用 `export_mano45`，回放时核对模型版本和左右手形状基。优化选项沿用相应的底层求解器。可单独调用 `adapt_input(data, source=..., side="right")` 查看转换后的输入，原有 `fit(model, points, camera)` 继续可用。

命令行可用相同的来源名。输入 JSON 另需填写 `side`，未指定 `--source` 时沿用原来的 JSON 解析。

```bash
python -m manoify examples/hand3d.json --source joints3d --mano models/MANO_RIGHT.pkl --solver lm --pose-dim 45 --pca-init-steps 15 --export-mano45 --out runs/unified
```

## 异拓扑网格转 MANO

完整手部网格可以使用任意顶点顺序。提供一组三维关节作为解剖锚点，顶点与关节在同一坐标系，左右手分批。输入 JSON 包含 `side`、`unit`、`vertices`（B × V × 3）、`faces`（F × 3，从 0 开始的三角面索引，全批共享）和 `joints_3d`（B × 21 × 3 或 4）。支持下文的 `joint_map` 和缺失点掩码。不同拓扑分批调用。

```bash
python -m manoify surface.json --mano models/MANO_RIGHT.pkl --out runs/surface --export-mano45 --obj --preview
```

```python
from manoify import Mano, fit_surface, export_mano45

model = Mano(path, pose_dim=15)
fit_result = fit_surface(model, vertices, faces, joints_3d, unit="m")
params = export_mano45(model, fit_result)
```

CLI 默认先用 15 维 PCA 和 180 步 Adam 拟合关节，再用 100 步联合优化关节和双向表面距离，`--steps` 只修改第二阶段。根据三角面法线混合最近顶点的切平面距离和欧氏距离。Python 接口的 `surface_weight` 默认 4，可降低不可靠表面的权重。`mean_error_mm` 为加权锚点残差，`chamfer_mm` 为双向最近顶点平均距离，两者均无法替代独立参考网格的误差。使用完整、三角面绕序一致、采样密度适中的网格。暂不支持无锚点裸网格的自动定位或残缺扫描补全。

另有同来源配对训练网格时，可用 `W = calibrate_surface(source_train_m, mano_train_m)` 学习 778 × V 的映射矩阵，再用 `fit_mesh(Mano(path, pose_dim=45), W @ source_new_m)` 转换 NumPy 批次。源网格手别、顶点顺序和拓扑须与校准时一致。这条路径无需新样本关节，需在独立受试者上检查泛化。

### 配对网格的分区域校准

当同一来源有多人的配对训练网格和解剖分区权重时，可以学习局部顶点对应，再用掌部和指节坐标系预测偏差。每次训练只用一种手别。两份网格在每个样本内使用同一坐标系和米制单位，源和目标各自保持固定顶点顺序。

```python
from manoify import Mano, RegionalMap, calibrate_regions, fit_mesh

model = Mano(path, pose_dim=45)
weights = model.layer.lbs_weights.cpu().numpy()
mapping = calibrate_regions(source_train_m, mano_train_m, source_weights, weights)
mapping.save("regional.npz")

mapping = RegionalMap.load("regional.npz")
vertices = mapping(source_new_m)
result = fit_mesh(model, vertices)
```

源权重形状为 V × R，目标为 778 × R，每行非负且和为 1，列语义必须对齐。上例使用 MANO 的 16 列，依次为腕掌、食指、中指、小指、无名指、拇指，每指按近端到远端排列三节。源分区需要预先重排或合并，每区至少有三个不共线的代表顶点。推理输入为 B × V × 3 的 NumPy 数组，无需关节。新拓扑需先验证对应，不能仅按顶点数截取。

校准文件含首个训练样本的居中源模板和学习系数，按原数据的使用权限保管。用独立受试者验证。可用 `palm_ridge_mm`、`local_ridge_mm` 调整岭回归强度，`blend` 为各区局部预测比例（标量或长度 R 的数组）。拟合器的输入残差只反映估计网格和 MANO 的差异，标注精度另用独立参考衡量。

### 可选的腕部软裁剪

源网格带有多余前臂时，可加 `--wrist-crop` 或传入 `fit_surface(..., wrist_crop=True)`。默认关闭。以腕点为中心，朝四个非拇指指根的可见点均值确定手掌方向，用掌长的 4% 作为 sigmoid 尺度，对腕后匹配在两个方向上逐渐降权。腕点不可见、可见指根少于三个或无法估计方向时，沿用原始权重。输入顶点全部保留，`chamfer_mm` 仍在完整网格上计算。已用配对数据校准关节定义时，先在独立验证样本上比较开关的效果。

## 从同拓扑网格恢复参数

输入 JSON 包含 `side`、`unit`（`m` 或 `mm`）和形状为 `[B,778,3]` 的 `mano_vertices`。需要确认手别和 MANO 的顶点顺序完全一致。仅凭顶点数无法判断对应关系。

```bash
python -m manoify registered.json --mano models/MANO_RIGHT.pkl --out runs/inverse --export-mano45 --obj --preview
```

独立网格拟合可按需限制关节更新。以下示例将每个局部关节的单步更新限制在 0.5 弧度，并在导出时将实际旋转转成主值。

```python
from manoify import fit_mesh, export_mano45

result = fit_mesh(model, vertices, unit="m", max_pose_step=0.5)
params = export_mano45(model, result, principal=True)
```

命令行对应 `--max-pose-step 0.5 --export-mano45 --principal`。限步覆盖 PCA 初始化、全姿态拟合和重试。只想规范化已有结果时，单独使用 `principal=True`。它先加回手部均值，按旋转轴取长度不超过 π 的等价向量，再减去均值。原始结果与形状不变。该操作不保证连续帧在 π 附近没有跳变。

若项目有明确的手型范围，可给 `fit_mesh` 传 `shape_limit=L` 或使用 `--shape-limit L`。只有存在手型分量超出 [−L, L] 的样本才会从截断后的解追加至多 10 步有界拟合。该限制可能增大网格残差，请按数据来源检查。两个求解选项仅用于独立同拓扑网格，默认均关闭。导出选项只影响 MANO45 交换文件，逐帧诊断仍保留求解参数。

启用手型上限时，返回值和逐帧诊断会保留重拟合前的系数绝对值峰值 `shape_peak_before_refit` 与输入残差 `error_before_refit_mm`。用前者与 L 比较可定位触发重拟合的行，用 `mean_error_mm - error_before_refit_mm` 可查最终残差增加量。若还启用接触修正，差值包含该步骤的影响。

默认用全部顶点做 20 步 LM 优化，前半用 PCA 初始化，后半求 45 维姿态。某个骨段的整体偏移超过 1 毫米时，从均值姿态额外求解一次，保留拟合目标更低的解。此处 `mean_error_mm` 为与输入网格的平均对应顶点距离。

所有使用 MANO 的拟合均可加 `--export-mano45` 输出批量 `mano45.json`。格式 `manoify.mano45.v1` 包含手别、相对手部均值的 45 维轴角偏移（弧度）、10 维手型、3×3 全局旋转和 MANO 原生腕点位置（米）。请另存模型版本和坐标系，回放时使用相同手别和模型。

```python
from manoify import Mano, export_mano45, fit_mesh, replay_mano45

model = Mano(path, pose_dim=45)
params = export_mano45(model, fit_mesh(model, vertices, unit="m"))
mesh = replay_mano45(model, params)["vertices_m"]
```

## 直接拟合三维关节

其他三维骨架可增加 `joint_map` 字段或调用 `map_joints_3d(joints, joint_map)`。此时源骨架可以有 N 个关节。按下述 21 点目标顺序填写源关节索引，从 0 起算，索引不可重复，缺失点填 `-1`。映射只处理顺序和缺失，解剖定义有差异时另做校准。

按[三维示例](../examples/hand3d.json)提供 `side`、`unit` 和 `joints_3d`，省略二维点和相机。单位为 `m` 或 `mm`，Python 接口默认米。每批同一手别，即使单手也保留批次维。传入 B × 21 × 3 的 XYZ，也可增加第 4 列置信度，范围为 0 到 1。缺失点填四个零。0、5、9、13、17 中至少三个观测点不共线。关节顺序与下方二维入口相同。

```python
import json
from pathlib import Path
from manoify import Mano, fit_3d

data = json.loads(Path("examples/hand3d.json").read_text())
model = Mano("models/MANO_RIGHT.pkl")
out = fit_3d(model, data["joints_3d"], unit=data["unit"])
print(out["mean_error_mm"].tolist())
_, v = model.geometry(out["pose"], out["shape"])
vertices_m = v @ out["rotation"].mT + out["translation_m"][:, None]
```

求解器用掌部几何估计朝向，重加权最小二乘求平移，再以三维距离优化旋转、姿态和手型。保留输入坐标系，不做尺寸归一化。输出 `translation_m` 为腕点位置，`pose` 是 30 个 MANO PCA 系数，`shape` 是 10 个手型系数。

`mean_error_mm` 仅统计有效观测的加权平均距离。FreiHAND 256 张开发图的全关节拟合误差为 1.69 mm，隐藏五个指尖后，缺失指尖误差为 6.98 mm。低拟合误差不能保证缺失点准确。

### 批量 LM 求解器

三维入口使用 `fit_3d(model, xyz, solver="lm")` 或 `--solver lm`，默认执行 15 步。支持 CPU 与 CUDA，每只手独立调整阻尼、判断是否接受更新，中心差分每组最多处理 256 只手。Adam 仍是默认求解器。两者使用相同的掩码、稳健误差与姿态和手型先验。

对于完整的 FreiHAND 评测关节，可以先用 30 维 PCA 估姿态，再放开 15 个关节的旋转。

```python
model = Mano("models/MANO_RIGHT.pkl", joint_convention="freihand", pose_dim=45).cuda()
out = fit_3d(model, xyz_m, solver="lm", pca_init_steps=15, steps=15)
```

对应命令行选项为 `--device cuda --solver lm --joint-convention freihand --pose-dim 45 --pca-init-steps 15 --steps 15`。初始化的 15 步另计，与 `initial_pose` 二选一。1–44 维使用 PCA，45 维返回相对 MANO 平均姿态的轴角偏移，单位为弧度。回放时使用相同维数和关节定义。默认 `mano` 使用运动学关节和 smplx 指尖，`freihand` 从变形后网格回归关节并使用该数据集的指尖索引。按输入来源选择。

在 [FreiHAND 256 例开发子集](../benchmarks/README.md)上，两阶段拟合的平均网格误差为 **0.784 mm**。隐藏五个指尖后为 1.593 mm。这个实验使用三维参考关节，不能据此推断单目 RGB 或跨骨架转换的精度。

### 多帧共享手型与观测偏移

同一个人、同一侧手、同一套关节定义的多帧三维数据可以放入一次调用。不同人或手别请分开。每帧仍可有不同的姿态、全局旋转和位置。支持缺失点掩码，无需配对 MANO 标注。逐帧模式仍为默认值。

```python
import json
from pathlib import Path
import manoify

data = json.loads(Path("sequence.json").read_text())
model = manoify.Mano("models/MANO_RIGHT.pkl", pose_dim=30)
result = manoify.fit(data, source="joints3d", model=model, sequence="offsets")
params = manoify.export_mano45(model, result)
offsets = result["offsets_m"]  # 整组共享，21 × 3，米
```

```bash
python -m manoify sequence.json --source joints3d --sequence offsets --mano models/MANO_RIGHT.pkl --export-mano45 --out runs/sequence
```

输入沿用三维关节 JSON，批次维为帧数，至少两帧。每帧至少三个有效掌部点且不共线。建议提供不同的手势。可换用 `interhand`、`umetrack`、`mediapipe` 输入。原始 MediaPipe 多手检测请先跟踪、筛选并按同一手归组。该离线模式不依赖帧顺序，也不做时间平滑。

- `sequence="shape"` 只共享手型。使用 `joint_regressor=...` 创建模型时，输出的 `joints_m` 遵循自定义关节定义。用原生 MANO 模型回放导出的 MANO45 参数可以得到同一网格和原生关节。
- `"offsets"` 还会估计各关节相对 MANO 的局部位置偏差。直接调用 `fit_sequence(model, xyz, mode="offsets")` 使用同一算法。局部偏移和接触精修需要原生 MANO 关节。默认 30 步 LM，前半逐帧初始化，后半联合优化。默认先验倍率 10，Python 参数 `offset_weight=0.25` 控制偏移的平方惩罚。
- 腕和指根偏移随掌部旋转，其余点随上一段指骨旋转。输出 `joints_m` 是标准 MANO 关节，`observation_joints_m` 是加上偏移后的观测预测，`mean_error_mm` 比较观测预测与输入。CLI 把整组偏移单独写入 `offsets_m.json`。标准网格由原生 MANO 参数回放，无需偏移文件。
- 手型和偏移有时能互相补偿。覆盖姿态单一或观测偏差随姿势变化时，关节残差下降仍可能使网格变差。请用独立参考验证来源兼容性。可选的接触精修需要 45 维模型和姿态先验，在共享求解后执行，保持手型与偏移不变。

### 单独指定指尖顶点

当 16 个骨架关节使用原生 MANO 定义，只有指尖位置不同时，加载模型时可传入 `tip_vertices`。按拇指、食指、中指、无名指、小指顺序提供五个互不重复的顶点编号，从 0 开始。以下编号在 [DexYCB](https://dex-ycb.github.io/) 的右手样本上核对过。

```python
from manoify import Mano

model = Mano("models/MANO_RIGHT.pkl", tip_vertices=[745, 317, 444, 556, 673])
```

命令行可传 `--tip-vertices 745 317 444 556 673`。此选项仅用于原生关节，不能与 FreiHAND 关节定义或自定义回归矩阵混用。同一组参数回放的网格不变，如需还原相同的关节点请保留这五个编号。其他手别和来源应单独核对。

### 校准其他骨架的关节定义

若有一批配对的 MANO 参考网格和原始三维关节，可以估计每个观测点在变形后网格中的位置。两组数据均用米，每对使用相同的坐标系和手别。校准集应覆盖多个人和姿态，用独立序列检查实际收益。

```python
import numpy as np
from manoify import Mano, calibrate_regressor, fit_3d

# 两个校准数组的形状分别为 [N,778,3] 和 [N,21,3 或 4]
reg = calibrate_regressor(train_vertices_m, train_joints_m)
np.save("landmarks.npy", reg)
model = Mano("models/MANO_RIGHT.pkl", joint_regressor=reg).cuda()
out = fit_3d(model, new_joints_m, solver="lm", steps=30, prior_weight=10)
```

每个点默认按跨帧加权平方距离选取最近的 32 个顶点，再求带 5 mm 岭正则的仿射组合。权重可负，每行和为 1。可选第 4 列是置信度，每个关节至少要有一次有效观测。输出腕点、平移和关节采用自定义定义，回放需加载同一矩阵。

命令行在三维输入和 `--mano` 基础上加 `--regressor landmarks.npy --solver lm --steps 30 --prior-weight 10`。矩阵和 `--joint-convention` 二选一。先验倍率默认为 1，同时缩放三维 Adam 和 LM 的姿态与手型惩罚，也作用于 PCA 初始化。噪声较大时可以试 10，干净输入可能受到过强约束。单段短片校准后换人可能退化。包内不含校准数据或矩阵。

### 三维 MANO 自碰撞精修

已有拟合流程默认不做额外精修。启用下列任一模式时，命令行自动使用 45 维姿态。提供同手别训练样本的 `training.npy`，形状为 N × 45，至少两行。每行是相对于 MANO 手部均值的 15 个局部轴角偏移，单位弧度，不含腕部旋转。用有代表性的训练姿态估计先验，数据和模型由使用者自行提供。

- `standard` 常规模式使用连续穿透深度约束，精修一次。
- `annotation` 标注模式只对仍有穿插的帧，从原始拟合姿态重试局部有符号距离场（SDF）。仅当重试完全消除检测到的穿插时替换常规结果。

```bash
python -m manoify examples/hand3d.json --mano models/MANO_RIGHT.pkl --solver lm --training-poses training.npy --contact-mode standard --out runs/standard
python -m manoify examples/hand3d.json --mano models/MANO_RIGHT.pkl --solver lm --training-poses training.npy --contact-mode annotation --out runs/annotation
```

每次最多 5 步，固定手型和腕部变换，分离目标 0.25 mm。两种模式均将相对精修前的帧平均顶点位移限制在 1 mm 内。输出的 `crossing_before_mm` 和 `crossing_after_mm` 是精修前后的交线总长，不能直接换算成穿透深度。可能仍有残余穿插。`objective` 是最终姿态按原始三维拟合目标计算的值，未计入额外的接触罚项。

```python
import numpy as np
import torch
from manoify import Mano, fit_3d, fit_prior

model = Mano("models/MANO_RIGHT.pkl", pose_dim=45)
training = torch.as_tensor(np.load("training.npy"), dtype=torch.float32)
prior = fit_prior(model, training, scale=0.8)
out = fit_3d(
    model,
    data["joints_3d"],
    unit=data["unit"],
    solver="lm",
    contact_mode="annotation",
    contact_prior=prior,
)
```

已有 45 维解可直接调用 [refine_contacts](../manoify/surface.py)。模型和张量需在同一设备。训练先验可跨批次复用。

## 透视拟合二维关键点

![二维观测、重投影及旋转视图](../examples/preview.png)

按[输入示例](../examples/hand.json)填写。每批同一手别，每个样本各有一行相机参数 `[fx, fy, cx, cy]`，单位为像素。裁剪或缩放图片时同步更新内参。点可以用 `[x, y]` 或 `[x, y, 置信度]` 表示。置信度范围为 0 到 1，遮挡点填 `[0, 0, 0]`。

0 是手腕，其后依次为拇指、食指、中指、无名指和小指，每指从根部到指尖各四点。需看到手腕以及 5、9、13、17 中至少三个指根。可用 `initial_pose` 传入自有初值。MANO 每只手输入 30 个 PCA 系数，简化骨架使用每指四个角度，共 20 个弧度值。

输出文件按输入顺序从 0000 开始编号。每次运行可指定不同目录，避免覆盖同名文件。每个 JSON 包含三维关节、二维重投影、平均像素误差、腕部位置、旋转矩阵、姿态和手型参数。坐标轴为 X 向右、Y 向下、Z 向前。完整字段和 Python 示例见[英文文档](fitting.md#fit-image-landmarks)。

## 怎样判断结果

在源码根目录运行 `python -m benchmarks.kinematics runs/mesh models/MANO_RIGHT.pkl runs/kinematics.json`，可以批量检查已有 MANO 输出中的关节超限、大扭转和手指网格穿插。可选 `--device cuda`。报告含逐帧角度与部位配对，交线长度与穿入深度不同。筛查阈值用于定位复核样本，详见[评测说明](../benchmarks/README.md)。

[单目 RGB 对照实验](../benchmarks/README.md)加入了可选的三维引导。JSON 的 `joints_3d` 为每只手 21 个预测三维关节，按相机坐标方向排列。设置 `--guide-weight 0` 时三维预测仅在掌朝向估计及前 1/3 步参与，默认 0.15 时后续仍有约束。没有三维输入时保留几何初始化。首轮实测中，对 RTMPose 二维输入添加 MediaPipe 三维引导会增加平均误差。

由腕部和指根估计掌平面，针对两种可能的倾斜方向分别优化，按每个样本的拟合代价选解。低像素误差仍可能伴随错误深度或穿插。请同时查看旋转视图。批量输入逐项独立求解，视频帧间没有连续性约束。

运行 `python -m unittest discover -s tests -v` 检查示例和数值结果。设置环境变量 `MANO_FILE` 指向可信模型可额外检查 MANO 几何。
