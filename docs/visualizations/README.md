# Manoify visual guide

[中文说明](README.zh-CN.md) · [Home](../../README.md) · [Technical report](../paper/Manoify.pdf) · [Methods](../paper/Manoify.md) · [Bibliography](../paper/references.bib)

## Compare two fits offline

**[Download the interactive viewer](explorer.html)** with GitHub’s **Download raw file** button, then open the saved HTML in a browser. If you cloned the repository, open `docs/visualizations/explorer.html` directly. It includes three examples, 24 pre-rendered angles each, English and Chinese labels, and no network requests. It does not run a solver.

Drag across the hands to change the viewpoint. Switch between **Surface** and **Source shift**. Select **Paper A** and **Paper B** to reproduce the views below. The mesh path sees 778 vertices. The joint path sees only the 21 joints regressed from that same prediction.

![Two FreiHAND cases with derived joints, the input mesh and both fitted surfaces shaded by displacement](../paper/qualitative.png)

**Read the colors and the numbers separately.** Warm colors show a larger change from the source after wrist centering. In B, fitting joints moves the surface by 2.036 mm on average, more than the 0.985 mm mesh fit. Yet after similarity alignment, the joint fit is closer to the dataset reference (4.790 vs. 5.077 mm). The first comparison measures fidelity to a prediction. The second measures agreement with a reference.

## Across 3,960 FreiHAND images

![Each dot compares both fitting routes on a single Graphormer prediction](../paper/paired.png)

All points lie on the right because fitting vertices better preserved every source mesh. Below the horizontal line, the joint fit matched the reference more closely. That happened on **1,567 of 3,960** images. Derived joints isolate the conversion step. They cannot establish the accuracy of an independent joint predictor. See [the paired protocol](../benchmark.md#paired-conversion).

## Single-frame annotation

![The workbench fits a right hand from imported Graphormer joints](../assets/workbench.png)

The workbench example uses the viewer’s open hand (FreiHAND 00002234) with its wrist centered and axes rotated for display. The 0.53 mm residual compares 21 fitted joints with the imported joints. The explorer compares 778 vertices with the predicted surface using the report’s fitting settings. These numbers answer different questions.

## Synchronized cameras and time

![Calibrated cameras and per-frame joint errors for one DexYCB sequence](../paper/multiview.png)

Each time step combines registered meshes from calibrated cameras. Across **200 sequences**, wrist-aligned MPJPE fell from 10.814 mm for individual views to 6.877 mm after fusion and 6.712 mm after shared shape and weak temporal regularization. The plot shows one sequence. Absolute wrist translation is outside this comparison. See [the fitting guide](../fitting.md#synchronized-mesh-views).

## Hand-object contact

![The workbench replays a drill grasp with four active anchors](../assets/grasp.png)

This local DexYCB replay uses HaMeR, TactoHand and a calibrated drill. Green dots mark the selected anchors on frame 39. The warm overlay is predicted contact probability. The 2.41 mm readout is a wrist-aligned change from the input prediction. Neither that number nor the presence of an anchor proves physical contact.

These workbench views show saved or fitted geometry in place of the original video or photographs. The repository includes renders, not captured frames, model files, weights or object tracks. [Workbench setup](../workbench.md) · [Contact constraints](../../ARCHITECTURE.md#physical-refinement-and-contact) · [Data requirements](../interaction-datasets.md)

The ten-page report documents the 0.9.0.dev1 research snapshot. Current workbench features can extend beyond the reported experiments. The document is a project technical report.
