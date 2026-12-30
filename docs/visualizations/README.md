# Manoify visual guide

[中文说明](README.zh-CN.md) · [Home](../../README.md) · [Technical report](../paper/Manoify.pdf) · [Methods](../paper/Manoify.md) · [Bibliography](../paper/references.bib)

## Open the workbench examples

These GIFs show the [local workbench](../../workbench/) in use. Playback skips some source frames and pauses for inspection. The timing does not measure inference speed. After [setup](../start.md), run `python workbench/server.py --lang en --open` from the source root. Open **Examples** to run a prepared sample or expand an entry to see the required files and model setup.

| Gallery entry | What runs | Inputs |
| --- | --- | --- |
| Open palm · 掌心 · 展开 | Landmark prediction and fitting | FreiHAND RGB, intrinsics, RTMPose and right-hand MANO |
| Multi-view · 多视角序列 | Fusion and fitting from saved HaMeR predictions | Synchronized photos, calibration and registered meshes |
| Drill replay · 手物回放 → 电钻 | Decoding saved annotations | DexYCB crops, hand parameters and calibrated object |
| Refit · 电钻抓握 · 重新拟合 | Tracking, inference and temporal fitting | Video and models, plus contact predictions and object data for no-slip fitting |

Follow the [RGB setup](../../README.md#local-annotation-workbench) for MANO and RTMPose. Your own photos require no dataset. To try the palm example, obtain the [FreiHAND evaluation ZIP](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) containing `evaluation_K.json` and `evaluation/rgb/`. Substitute its path below.

```bash
manoify models use freihand ./FreiHAND_pub_v2_eval.zip
manoify models check mano rtmpose freihand --side right
manoify-workbench --lang en --open
```

The workbench reads four photos and matching cameras directly from the archive. It opens the palm and predicts fresh landmarks. Run `manoify models forget freihand` to unregister the archive without deleting it.

DexYCB replay and fusion require separate prepared inputs under `MANOIFY_LOCAL`. The synchronized sequence uses `metric/scale41/s07_01/`. Drill replay uses `workbench/grasps/drill.npz` and its matching thumbnail. See the [multi-view loader](../../workbench/engine.py) and [grasp replay](../../workbench/server.py).

## Single-frame annotation

![Rotating a palm, switching to wireframe, comparing the mesh with the photo and replaying the fit](../assets/workbench-en.gif)

Select **Palm · Open**, then **Front**. FreiHAND `00000768` shows a right palm with the thumb on the right. Drag the mesh and switch on **Wire** to inspect finger flexion. Select **Mesh** under the photo, then **Compare** to drag the divider. The timeline replays the 180 Adam steps.

The final [0.72 px readout](../assets/workbench-en.png) is the mean reprojection residual against RTMPose landmarks on the original 224 × 224 photo. The demo was recorded on an RTX 3080 with all sample groups configured. The same workbench displays setup steps for unavailable samples. Results may vary by device. The legacy 256 × 256 cache scales intrinsics with the image.

## Synchronized cameras and time

![Orbiting the calibrated cameras, switching synchronized views and playing the fused mesh sequence](../assets/rig-en.gif)

Open **Multi-view sequence** or append `#rig` to the local URL. The demo starts on [source frame 54](../assets/rig.png) of DexYCB `20200928_155212`, time step 9 of 16. Seven views contribute to this frame. Select a camera number to inspect its image and toggle **Camera** to inspect the mesh up close. The 0.23 mm residual is relative to the fused surface. The scene uses a reference wrist position for display.

## Hand-object contact

![A hand picks up the drill. The 3D view rotates to reveal contact probabilities and four no-slip anchors.](../assets/grasp-en.gif)

Choose **Drill** or append `#grasp/drill` to the local URL. The demo pauses at [source frame 39](../assets/grasp.png), the 40th of 57 frames, to rotate the 3D view. HaMeR supplies the hand pose. Calibrated data supply the object and its trajectory. Warm colors show TactoHand contact predictions and 4 green dots mark the no-slip anchors. The 2.41 mm readout measures wrist-aligned joint displacement from the original prediction. Choose **Settings** to refit the video. [Object data requirements](../interaction-datasets.md).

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

Workbench recordings and stills include [FreiHAND](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) imagery by Zimmermann et al., ICCV 2019, for non-commercial research only, and [DexYCB](https://dex-ycb.github.io/) imagery by Chao et al., CVPR 2021, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The workbench displays crops, landmarks, reconstructed surfaces and contact overlays. Dataset imagery remains subject to its original terms and is excluded from the code’s MIT license. [Full citations](../paper/references.bib).
