# Manoify visual guide

[中文说明](README.zh-CN.md) · [Home](../../README.md) · [Technical report](../paper/Manoify.pdf) · [Methods](../paper/Manoify.md) · [Bibliography](../paper/references.bib)

## Open the workbench examples

These screenshots come from the [workbench in this repository](../../workbench/). After [setup](../workbench.md), run `python workbench/server.py --port 8813 --open` from the source root. The port is configurable. The gallery depends on local data.

| Gallery entry | What runs | Inputs |
| --- | --- | --- |
| Open palm · 掌心 · 展开 | Landmark prediction and fitting | FreiHAND RGB, intrinsics, RTMPose and right-hand MANO |
| Multi-view · 多视角序列 | Fusion and fitting from saved HaMeR predictions | Synchronized photos, calibration and registered meshes |
| Drill replay · 手物回放 → 电钻 | Decoding saved annotations | DexYCB crops, hand parameters and calibrated object |
| Refit · 电钻抓握 · 重新拟合 | Tracking, inference and temporal fitting | Video and models, plus contact predictions and object data for no-slip fitting |

A fresh checkout has no dataset caches. To try your own photo, set `RTM_HAND` to the [RTMPose Hand5 archive](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip), choose **导入**, confirm the side and crop, and click **开始拟合**. Set `MANOIFY_LOCAL` to an existing sample directory if available. See the loaders for [photos and synchronized views](../../workbench/engine.py) and [grasp replay](../../workbench/server.py).

Paths are relative to `MANOIFY_LOCAL`. The open palm comes from the RGB array in `metric/finish83/fh/ua/000768.npz`. The loader reads the photo, intrinsics and ID, then predicts fresh landmarks. The synchronized sequence uses `metric/scale41/s07_01/`. Drill replay uses `workbench/grasps/drill.npz` and its matching thumbnail. These are local cache paths. Raw dataset archives use a different layout.

## Single-frame annotation

![A right palm, predicted landmarks, the front view of the mesh and reprojection residuals](../assets/workbench.png)

Select **掌心 · 展开**, then **正视**. FreiHAND `00000768` shows a right palm with the thumb on the right. Toggle **关键点** to see the unobstructed photo, drag the mesh to inspect finger flexion and replay the 180 Adam steps.

The 0.83 px readout is the mean reprojection residual against RTMPose landmarks. This gallery cache resized a 224 × 224 photo to 256 × 256 while retaining the original intrinsics. Avoid drawing conclusions about absolute camera-space position. Match the intrinsics to the image resolution when using the original data.

## Synchronized cameras and time

![DexYCB source frame 54 with camera frusta and the fused hand](../assets/rig.png)

Open **多视角序列** or append `#rig` to the local URL. The screenshot shows DexYCB `20200928_155212` at time step 9 of 16, source frame 54. Seven views contribute to this frame. Select a camera number to inspect its image and toggle **相机** to inspect the mesh up close. The 0.23 mm residual is relative to the fused surface. The scene uses a reference wrist position for display.

## Hand-object contact

![Drill video crop, hand and object geometry, predicted contact and no-slip anchors](../assets/grasp.png)

Choose **电钻** or append `#grasp/drill` to the local URL. The 40th of 57 frames has source index 39. HaMeR supplies the hand pose. Calibrated data supply the object and its trajectory. Warm colors show TactoHand contact predictions and 4 green dots mark the no-slip anchors. The 2.41 mm readout measures wrist-aligned joint displacement from the original prediction. Choose **换方案** to refit the video. [Object data requirements](../interaction-datasets.md).

## Paired experiments from the report

The report covers the 0.9.0.dev1 research snapshot. It compares fitting all 778 Mesh Graphormer vertices with fitting 21 joints regressed from the same prediction. The workbench examples above have their own inputs and metrics.

![Two FreiHAND cases with derived joints, the input mesh and both fitted surfaces shaded by displacement](../paper/qualitative.png)

**Read the colors and the numbers separately.** Warm colors show a larger change from the source after wrist centering. In B, fitting joints moves the surface by 2.036 mm on average, more than the 0.985 mm mesh fit. Yet after similarity alignment, the joint fit is closer to the dataset reference (4.790 vs. 5.077 mm). The first comparison measures fidelity to a prediction. The second measures agreement with a reference.

## Across 3,960 FreiHAND images

![Each dot compares both fitting routes on a single Graphormer prediction](../paper/paired.png)

All points lie on the right because fitting vertices better preserved every source mesh. Below the horizontal line, the joint fit matched the reference more closely. That happened on **1,567 of 3,960** images. Derived joints isolate the conversion step. They cannot establish the accuracy of an independent joint predictor. See [the paired protocol](../benchmark.md#paired-conversion).

### Multi-view evaluation

![Calibrated cameras and per-frame joint errors for one DexYCB sequence](../paper/multiview.png)

Each time step combines registered meshes from calibrated cameras. Across **200 sequences**, wrist-aligned MPJPE fell from 10.814 mm for individual views to 6.877 mm after fusion and 6.712 mm after shared shape and weak temporal regularization. The plot shows one sequence. Absolute wrist translation is outside this comparison. See [the fitting guide](../fitting.md#synchronized-mesh-views).

## Image credits

The workbench screenshots include [FreiHAND](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) imagery by Zimmermann et al., ICCV 2019, for non-commercial research only, and [DexYCB](https://dex-ycb.github.io/) imagery by Chao et al., CVPR 2021, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The workbench displays crops, landmarks, reconstructed surfaces and contact overlays. Dataset imagery remains subject to its original terms and is excluded from the code’s MIT license. [Full citations](../paper/references.bib).
