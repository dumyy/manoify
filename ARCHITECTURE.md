# Manoify architecture

[中文版](ARCHITECTURE.zh-CN.md) · [Home](https://github.com/dumyy/manoify/blob/main/README.md) · [Fitting](https://github.com/dumyy/manoify/blob/main/docs/fitting.md) · [Visual guide](https://github.com/dumyy/manoify/blob/main/docs/visualizations/README.md) · [Technical report](https://github.com/dumyy/manoify/blob/main/docs/paper/Manoify.pdf)

Manoify converts hand observations into editable MANO parameters. Use the Python library or CLI for landmarks and meshes. Single images can use interchangeable predictors. Videos use tracked image crops for native MANO inference or 2D landmark fitting. Existing MANO45 exports go straight to the decoder.

`predictors.py` loads the selected model. `export_predictor.py` runs only during model preparation. HaMeR and WiLoR rotations go through `native_mano45`, MobRecon and Graphormer provide registered vertices, and RTMPose provides pixel observations. A2J-Transformer+ predicts pixel locations and relative depth. Backprojection with intrinsics and a palm-based wrist depth estimate supplies 21 metric points to `joints3d`. The workbench reports joint residuals and labels depth as estimated. Explicit `source="hamer"` or `"wilor"` calls retain the existing vertex path. `benchmark.py` compares adjacent processing stages.

## How a request travels through the system

![Python, CLI and workbench entry points branch into observation fitting or direct parameter replay](docs/assets/architecture.png)

Choose the entry point first. The library and CLI share automatic routing. The workbench dispatches by media type and calls the corresponding fitting or replay path.

| Input | Entry in the code | Next step |
| --- | --- | --- |
| Python or CLI data | `adapters._auto_input` | Normalize the observation, select a solver or decode a compatible record |
| RGB image | `Engine.photo` or `Engine.media` | Predict parameters, vertices or joints. RTMPose follows the 2D path |
| Imported observations | `annotations.observations` | `Engine.solve` fits points or registered vertices. `Engine.multi` fuses synchronized registered meshes |
| Saved workbench record | `Engine.restore` | Decode without fitting and restore the available observations |
| Video | `Engine.media` | Follow the [two video paths](#video-in-the-workbench) |

`annotations.export` writes a result on request. A landmark edit triggers a new fit only on request. Evaluation runs separately.

- **Python** exposes the API through `manoify/__init__.py`. `fit(data, model=model, mode="auto")` selects a path in `adapters.py` and reports it in `route`. The positional call `fit(model, points, camera)` invokes the 2D solver directly.
- **CLI** reads files and options in `manoify/__main__.py`. The `--auto` flag shares the Python routing logic and writes `route.json`.
- **Workbench** requests and jobs live in `workbench/server.py`. The `Engine` in `engine.py` orchestrates fitting, editing and replay. `annotations.py` parses observations and exports JSON or NPZ with source frame IDs, or a single OBJ. The workbench extends the shared MANO45 parameters with observations and video context.
- **Runtime** uses `paths.py` for local paths, `devices.py` for inference device selection and memory fallback, and `media.py` for video capture and temporary files.
- **Models** live in `models.py`. `Mano` loads a trusted, separately licensed model of the selected side using `smplx`. `Skeleton` demonstrates joint fitting without model assets and cannot export MANO parameters.

Paths in this guide are relative to the source root. A wheel installs `workbench/` as `manoify.workbench` and both architecture guides under `share/doc/manoify/` in the installation prefix.

## Choose a fitting path

`B` counts input rows for the same hand side. The common 21-landmark order starts at the wrist, then follows the thumb, index, middle, ring and little fingers. The following table describes `mode="auto"`.

| Input | Method | Computation |
| --- | --- | --- |
| `points [B,21,2]` in pixels and `camera [B,4]` | `joints2d` · `solver.fit` | Initialize from palm geometry and optimize perspective reprojection with Adam. Intrinsics are `fx, fy, cx, cy` |
| `joints_3d [B,21,3]` in `m` or `mm` | `joints3d` · `solver.fit_3d` | Auto defaults to batched LM for 3D joint residuals. Direct `fit_3d` defaults to Adam |
| Multiple 3D frames of one hand with a scalar `track_id` | `sequence` · `sequence.fit_sequence` | Share shape across frames and solve pose and rigid motion per frame. An ordinary batch has independent rows |
| `mano_vertices [B,778,3]` in MANO order | `mesh` · `mesh.fit_mesh` | Fit corresponding vertices with LM. Check vertex order even when the vertex count matches |
| Other topology with `vertices`, `faces` and 21 `joints_3d` anchors | `surface` · `transfer.fit_surface` | Align joints first, then optimize symmetric surface distance with Adam. Optional wrist downweighting |
| `manoify.mano45.v1` | `replay` · `mesh.replay_mano45` | Decode with a native 45D model of the same side, without iteration |

### Initialization, observations and constraints

For 2D fitting, `initial_pose` sets the starting point. Each iteration computes 3D joints from the current MANO parameters, projects them into the image and compares them with the observed pixels. Optional `joints_3d` guide the initial orientation and early optimization. `guide_weight` controls their later influence. Pixels and intrinsics alone are sufficient to run the solver. Depth, hand shape and occluded poses can remain ambiguous.

Joint arrays accept confidence in an extra column. After joint mapping, `weights [B,21]` multiplies confidence. Zero excludes an observation. Initialization still needs enough valid palm points. Independent registered meshes accept `[B,778]` vertex weights. For other topologies, joint weights affect the anchors only.

Explicit `source="hamer"` or `"wilor"` selects the `pred_vertices` adapter in `adapters.py`. MediaPipe image and world landmarks take different paths. When adding a predictor, check handedness, mirroring, joint order, units and camera axes before reusing a solver. The workbench WiLoR detector supplies boxes and side labels only.

### Sharing information across frames and cameras

- **3D tracks** can share shape. The `offsets` mode in `sequence.py` also models differences in joint definitions. Corrections apply to predicted joints while MANO still defines the surface.
- **Synchronized meshes** supply `hand_id`, `sync_id`, `camera_id` and a `camera_to_world` rotation per row in `views`. `multiview.prepare_views` groups by hand and time, rotates active meshes into common axes and centers them at the wrist. The fused result preserves world orientation. Absolute world position requires additional information. `views.weights` can exclude observations. Trace the rows with `route.input_rows` and `route.skipped_rows`. Use `sequence="shape"` for shared shape or `"smooth"` to add weak temporal regularization.
- **Geometry refinement** uses `joint.py`, `kinematics.py`, `surface.py` and `collision.py` for optional kinematic and self-penetration constraints. `standard` applies a penetration-depth pass. For unresolved cases, `annotation` retries from the original solution with a local signed distance field and the same displacement budget.
- **Optional calibration** lives in `calibration.py` and `regional.py`. Learning correspondences requires paired surfaces. Estimating multiview mesh error requires a quality profile. The geometric fitting paths can operate on unseen subjects without calibration.

## Video in the workbench

![After sampling and tracking, 2D reprojection fitting and native 3D prediction lead to separate sequence modes](docs/assets/video.png)

| Route | What changes during optimization | Coordinates |
| --- | --- | --- |
| RTMPose | Independent fits, shared shape, or shared shape with temporal terms | Wrist translation in the input camera frame. Estimated intrinsics limit metric accuracy |
| HaMeR or WiLoR | `direct` keeps the prediction. `smooth` optimizes pose and rotation. `temporal` also fixes shape to the track median. `physical` adds self-collision penalties | Wrist relative until a calibrated placement step |

Fewer than 3 valid native samples trigger direct playback. Correcting a **2D** observation and requesting a refit runs the sequence again. The native 3D path uses the network joints as soft targets. Neither route exports held or interpolated display frames as new fits.

**Native video.** `native_video.py` mirrors left crops and conjugates predicted rotations back into the left hand frame. `Engine.native_sequence` decodes the original wrist-relative joints for comparison. Direct playback keeps the prediction. Refinement updates 45 local pose coordinates and rotation with soft 3D targets and joint second differences on contiguous samples. Shared modes use the median shape over the track. Physical mode adds separation planes. Optional grasp stabilization solves again from the initial prediction. Ordinary native video uses zero wrist translation. With a calibrated object, `interaction.position_track` estimates wrist translation from image landmarks while the original 3D observations stay wrist-relative.

1. `Engine.media` reads the input. `detection.py` supports WiLoR or MediaPipe and `video.HandTrack` follows one target. The workbench estimates missing intrinsics. It transforms pixels and camera intrinsics consistently when cropping.
2. `Engine.solve` fits usable observations with a 30D PCA pose. In temporal mode, `video.continuous_seed` chooses a consistent set of initial poses. `video.refine_sequence` jointly optimizes shared shape and per-frame pose, rotation and wrist position. Temporal terms penalize changes in velocity for wrist-relative joints and the wrist. They account for sampling intervals and break at long gaps.
3. `app.js` and `view.js` display observations, projections and 3D results. Refitting after a landmark edit solves the video sequence again. `review.py` and `review.js` distinguish fitted, skipped, missed and invalid samples.
4. Source review follows the original timeline. It can interpolate between successful fits separated by at most twice the stride. Longer gaps and the tail hold the last fit. Before the first fit only the source appears. A separate mode holds across all gaps. Interpolated and held poses are display-only and never add fitted samples or editable observations.

## Physical refinement and contact

![Predicted contact probability on the palm, calibrated drill and four projected anchors](docs/assets/contact.png)

The palm view shows TactoHand probabilities from low (blue) to high (red). At right, four green dots mark selected anchors projected onto another view of the same grasp. The object pose comes from calibration. A high probability alone cannot locate the object.

- **Hand geometry.** Joint limits and self-intersection checks use the hand model alone. The report describes the separate post-fit correction in Section 3.10.
- **Video only.** `interaction.analyze` aligns external predictions to the source frame IDs. A contact map needs no object. Eligible temporal fits can stabilize finger spacing or estimate a local rigid grip with at least three non-collinear anchors. Native stabilization restarts from the network prediction.
- **Calibrated object.** With intrinsics, a signed distance field and an object-to-camera transform per frame, the solver penalizes penetration and sliding in object coordinates. For native predictions, 2D landmarks place the wrist. The finger target remains 3D. Displaying a mesh alone runs no contact solver.

The workbench loads locally configured examples through `server.replay_grasp` and `Engine.restore`. [See a saved example](https://github.com/dumyy/manoify/blob/main/docs/visualizations/README.md#hand-object-contact) and [prepare the required inputs](https://github.com/dumyy/manoify/blob/main/docs/interaction-datasets.md). Example videos, weights and scene files are separate from the package.

## Output and replay

`mesh.export_mano45` expands PCA coefficients and stores `format`, `side` and the fields below. Here `B` counts output instances, which can be fewer than the input rows after view fusion.

| Field | Shape | Meaning |
| --- | --- | --- |
| `pose` | `[B,45]` | Axis-angle offsets from the MANO mean for 15 local joints, in radians |
| `shape` | `[B,10]` | Shape coefficients |
| `rotation` | `[B,3,3]` | Global rotation matrices |
| `translation_m` | `[B,3]` | Translation of the model wrist origin in metres |

For row vectors, `v_out = v_local @ rotation.T + translation_m`. Replay returns `joints_m [B,21,3]` and `vertices_m [B,778,3]`. Editable workbench results also retain observations, camera information and frame mappings. Keep those results for subsequent landmark edits. OBJ holds one frame of geometry and MP4 supports visual review.

After installing the MANO dependencies, set `MANO_DIR` to your licensed model directory. Run this example from the source root to check replay on the included synthetic 3D hand.

```python
import json
import os
from pathlib import Path

import torch
import manoify

model = manoify.Mano(Path(os.environ["MANO_DIR"]) / "MANO_RIGHT.pkl", pose_dim=45)
data = json.loads(Path("examples/hand3d.json").read_text(encoding="utf-8"))
result = manoify.fit(data, model=model, mode="auto")
params = manoify.export_mano45(model, result)
decoded = manoify.replay_mano45(model, params)
print(result["route"], decoded["vertices_m"].shape)
for field in ("joints_m", "vertices_m"):
    torch.testing.assert_close(decoded[field], result[field], atol=1e-6, rtol=0)
```

## Evaluation and extension points

`manoify/evaluate.py` and `benchmarks/` score outputs separately from fitting. Residuals measure agreement with the input. MPJPE and MPVPE against independent references measure joint and mesh reconstruction accuracy. Fix joint conventions, units, alignment and sample selection before comparing raw predictions and fitted outputs. With joint-only references, report joint accuracy and geometric diagnostics.

| Change | Start here | Check |
| --- | --- | --- |
| Joint convention or confidence | `manoify/adapters.py` | `tests/test_adapters.py` and `tests/test_observations.py` |
| New objective or pose limits | `manoify/solver.py` and `manoify/mesh.py` | `tests/test_fit.py` and `tests/test_mesh_limits.py` |
| Annotation exchange and video files | `workbench/annotations.py` and `workbench/media.py` | `tests/test_workbench_io.py` |
| Device selection and fallback | `workbench/devices.py` | `tests/test_workbench_devices.py` |
| Video fitting and playback | `workbench/video.py` and `workbench/review.py` | `tests/test_workbench_video.py` and `tests/test_workbench_review.py` |
| Native MANO video | `workbench/native_video.py` | `tests/test_workbench_native_video.py` |
| Video contact prediction, grasp stability and object-relative refinement | `workbench/interaction.py` and `workbench/grasp.py` | `tests/test_workbench_interaction.py` |
| Evaluation protocol | `manoify/evaluate.py` and `benchmarks/` | `tests/test_evaluate.py` and paired comparisons on the same samples |

The source package includes installation in `README.md`, API examples in `docs/fitting.md`, operating instructions in `docs/workbench.md` and evaluation notes in `docs/evaluation.md`.
