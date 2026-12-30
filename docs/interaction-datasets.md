# 标定手物交互的数据准备

[工作台](workbench.md) · [接触与防滑图解](../ARCHITECTURE.zh-CN.md#几何精修与手物接触) · [实际示例](visualizations/README.zh-CN.md#手物接触)

工作台一次处理一只手和一个刚体。选择连续 RGB 视频、固定内参、一份按米标定的物体表面和与视频同步的物体到相机变换。数据需自行按各数据集的使用条款获取。请参照[物体 NPZ 字段](workbench.md#视频手物接触)准备输入。

## 实际验证

[DexYCB](https://dex-ycb.github.io/) 的[官方示例](https://github.com/NVlabs/dex-ycb-toolkit/blob/master/examples/visualize_pose.py)展示了如何读取内参、YCB 网格和物体位姿。用序列元数据的 `ycb_grasp_ind` 选取 `ycb_ids` 和逐帧 `pose_y` 的同一个槽位，物体编号和数组下标不同。按[类别映射](https://github.com/NVlabs/dex-ycb-toolkit/blob/master/dex_ycb_toolkit/dex_ycb.py)查找文件名，例如编号 6 对应 `007_tuna_fish_can`，编号 15 对应 `035_power_drill`。载入后还需与原始 RGB 对照。已用 S1 验证集的电钻和金枪鱼罐头验证此流程。两段都来自同一位受试者。

1. 固定相机与连续区间，核对 RGB 和位姿帧号。将每帧的 3×4 变换补齐为 4×4 齐次矩阵。位姿、视频和视频摘要按同一顺序生成。检测丢帧时保留完整物体轨迹。
2. 在原始网格坐标系生成带符号距离场，按 Z、Y、X 存储。网格首末采样点按 X、Y、Z 写入边界。重用同款物体时，确认模型版本、原点、方向和单位一致。两段验证使用 2 mm 采样间隔。
3. 先用「显示物体」检查几何和轨迹，再用「物体防滑」联合拟合。绿点是约束使用的锚点。复核锚点与表面的距离、相对物体的移动和穿透深度，单看运动稳定性容易把悬空误认为接触。
4. 保留原三维手姿作对照。同时报告腕对齐与相机系误差，按源帧对齐，排除无效参考并报告覆盖率。手部真值仅供评分。物体位姿属于额外输入。

## 其他候选数据

下表仅核对官方资料，尚未通过本工作台的跨数据集验证。优先选择训练或验证划分的固定相机、刚体片段。

| 数据集 | 适合验证的内容 | 接入时需核查 |
| --- | --- | --- |
| [HO-Cap](https://github.com/IRVLUTD/HO-Cap) | 多相机抓取，提供模型、标定和物体位姿 | 将序列中的物体变换表示到所选 RGB 相机系，核对物体顺序 |
| [HO-3D v3](https://github.com/shreyashampali/ho3d) | YCB 物体与严重遮挡 | 先验证 OpenGL 与相机坐标转换，再检查模型原点与尺度 |
| [HOT3D](https://github.com/facebookresearch/hot3d) | 第一视角下的手和物体运动 | 同步物体与头显时间戳，使用标定校正图像并按 QA 掩码拆分片段 |
| [H2O](https://github.com/taeinkwon/h2odataset) | 固定视角和头戴视角的同一动作 | 核对 obj_pose_RT 与网格坐标、类别、手别和权限，一次一只手 |
| [HOI4D](https://github.com/hoi4d/HOI4D_Script) | 多种物体类别与交互动作 | 仅选刚性实例，逐例核对 CAD 尺度和位姿完整性 |
| [ContactPose](https://github.com/facebookresearch/ContactPose) | 物体接触区域与抓握部位 | 接触图可用于空间核查，不能单凭一张接触图验证逐帧滑移 |
| [ARCTIC](https://arctic.is.tue.mpg.de/) | 双手和关节物体 | 物体开合时单一刚体变换失效，暂留作后续参考 |
