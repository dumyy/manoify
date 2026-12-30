# Fitting and conversion guide

[Project home](../README.md) · [中文版](fitting.zh-CN.md) · [Workbench](workbench.md) · [Evaluation](evaluation.md) · [Architecture](../ARCHITECTURE.md) · [Visual examples](visualizations/README.md) · [Equations](paper/Manoify.pdf)

Run the examples from the source root. Pass existing observations directly to Python or the CLI. For image inputs, [prepare a predictor](predictors.md) first.

[MANO setup](#set-up-mano) · [Routing](#unified-prediction-input) · [Weights](#optional-observation-weights) · [Multiple cameras](#synchronized-mesh-views) · [Sequences](#offline-sequences) · [Other topologies](#convert-a-different-hand-topology) · [Registered meshes](#recover-parameters-from-registered-meshes) · [3D joints](#fit-metric-3d-observations) · [2D landmarks](#fit-image-landmarks)

## Try it on CPU

Run these commands in a Python 3.10+ virtual environment from the repository root.

```bash
python -m pip install .
python -m manoify examples/hand3d.json --out runs/metric --preview
python -m manoify examples/hand.json --out runs/image --preview
```

Inspect `hand-0000.png` and `hand-0000.json` in each output folder. Neither example requires a model download or a display server. Use `--device cuda` with a CUDA-enabled PyTorch installation. The default is 180 Adam steps, adjustable with `--steps`.

## Set up MANO

1. Review the [MANO terms](https://mano.is.tuebingen.mpg.de/license.html) and [smplx license](https://github.com/vchoutas/smplx/blob/main/LICENSE). Obtain your own model from the [MANO project](https://mano.is.tue.mpg.de/).
2. Put a trusted `MANO_RIGHT.pkl` in `models/` or supply its path below. Model loading can execute pickle code. Use only files from a trusted source.
3. Install the optional backend and export a local mesh.

```bash
python -m pip install ".[mano]"
python -m manoify examples/hand3d.json --mano models/MANO_RIGHT.pkl --out runs/mesh --preview --obj
```

For left hands use `MANO_LEFT.pkl` and set `side` to `left`. The preview shows the rotated mesh. The OBJ is in metres, in the input frame for 3D or the camera frame for 2D. The loader handles legacy Chumpy array constants and indexed views. Other Chumpy graphs may require conversion. The optional backend uses the mean hand pose and 30 PCA components.

## Unified prediction input

Use the [predictor table](predictors.md) to identify the observation. With 2D points, supply intrinsics. With a different mesh topology, supply faces and 21 joint anchors. For synchronized fusion, the views must contain registered meshes. Compatible MANO45 parameters can skip fitting.

### Automatic selection

```python
import json
from pathlib import Path
import manoify

model = manoify.Mano("models/MANO_RIGHT.pkl", pose_dim=45)
data = json.loads(Path("examples/hand3d.json").read_text())
result = manoify.fit(data, model=model, mode="auto")
print(result["route"])
```

Use `--auto --mano models/MANO_RIGHT.pkl` on the CLI and inspect `route.json`. Existing explicit calls are unchanged. Supply a matching model and use `source=`, a JSON source field or `--source` to disambiguate model outputs. Always identify UmeTrack, HaMeR and WiLoR explicitly.

Auto selects perspective fitting for points with intrinsics, independent LM for metric 3D landmarks, registered mesh fitting for mano_vertices and anchored surface fitting for vertices with faces and joint anchors. A single scalar `track_id` declares that all 3D skeleton rows belong to one hand and enables shared shape for multiple frames. A batch alone implies no temporal relationship. Native MANO45 exports replay directly with a 45D model.

### Optional observation weights

Pass a Boolean mask or finite scores in [0, 1]. Zero excludes an observation. Positive scores are normalized within each fit or synchronized group. By default no visibility threshold is applied.

```python
result = fit(
    {"joints_3d": joints_m, "unit": "m", "weights": valid}, mode="auto", model=model
)  # valid has shape [B,21]
data["views"]["weights"] = [1.0, 0.25, 0.0]  # example for three input rows
result = fit(data, mode="auto", model=model)
```

- For joints, `weights` is in canonical 21-point order after mapping. It multiplies any confidence already stored in the last column. For 2D fits it affects pixels only. An optional 3D guide accepts its own fourth confidence column. With unregistered surfaces, only the joint anchors are weighted. Masked coordinates may be zero or NaN in tensors. Initialization still needs valid palm observations.
- For independent registered meshes use `weights` of shape `[B,778]`, also available in `fit_mesh`. Preserve all vertex indices and enough observed palm vertices to determine orientation. Residuals only describe the observed region.
- For complete calibrated mesh views use `views.weights` of shape `[B]` instead of per-vertex weights. Relative weights affect the geometric median and the shared fit. Zero-weight rows are removed before initialization and quality estimation. Soft weights do not recalibrate the quality profile.
- `route.input_rows` retains original indices and `route.skipped_rows` lists excluded rows when present. Empty times are omitted and the remaining timestamps retain their gaps. All-empty input or insufficient evidence for the chosen sequence mode raises an error. Without a synchronized pair, independent fitting keeps the active camera coordinates.

Use the same JSON fields with `--auto`. The weights apply to observations only. Pose, shape, motion and contact terms keep their original settings.

### Synchronized mesh views

Add a `views` mapping to a same-side mesh batch. Supply one hand ID, synchronization ID, camera ID and camera-to-world rotation per input row.

```python
data = {
    "mano_vertices": meshes_m,
    "unit": "m",
    "side": "right",
    "views": {
        "hand_id": ["p1-R", "p1-R", "p1-R", "p1-R"],
        "sync_id": [10, 10, 11, 11],
        "camera_id": ["A", "B", "A", "B"],
        "camera_to_world": rotations,  # 4 x 3 x 3
    },
}
out = manoify.fit(data, model=model, mode="auto")
print(out["route"]["input_rows"])  # [[0, 1], [2, 3]]
```

Exclude empty and out-of-frame crops first. Use physical camera axes. Each hand and instant forms a group, ordered by first occurrence. Fusion subtracts the regressed wrist, rotates the vertices to shared world axes, takes a geometric median over whole meshes and fits MANO. Singleton groups in a fused batch use the same wrist-relative frame. Translation is a fit offset. Absolute world position is unavailable.

Missing view fields or no synchronized pairs preserve the original coordinates and independent rows with a reason in the route. Invalid rotations, duplicate cameras within a group and inconsistent lengths raise errors. Optional mesh contact refinement requires a 45D model, contact mode and trained prior.

#### One shape across multiple views and instants

For multiple synchronized observations of one hand over time, opt in with

```python
out = manoify.fit(data, model=model, mode="auto", sequence="shape")
```

Use `--auto --sequence shape` on the CLI. Supply one hand ID and at least two synchronization IDs, including at least one instant with two or more cameras. An explicit shared fit requires all view fields. The default continues to fit each instant independently.

Fused meshes initialize a joint fit to every valid camera, with equal total weight per instant. The result shares one shape while retaining separate poses and rotations. There is no motion smoothing or ordering prior. Output follows first group occurrence. The reported `mean_error_mm` compares to the fused target at each instant. Independent label accuracy needs separate evaluation. The whole sequence is held in memory.

#### Weak smoothing and quality estimates

Use `sequence="smooth"` with 45D MANO for a continuous multiview track of one hand. This adds weak temporal smoothing and local joint angle penalties to the shared shape fit. Supply at least three instants in chronological order of first occurrence. Integer `sync_id` values can serve as frame numbers. For string IDs, supply `data["views"]["time"]` with one number per input view, equal within each group and strictly increasing between groups. Intervals are normalized by their median. Preserve sampling gaps and start a new fit at a cut.

```python
import json
from pathlib import Path

profile = json.loads(Path("quality-profile.json").read_text(encoding="utf-8"))
out = manoify.fit(
    data, model=model, mode="auto", sequence="smooth", quality_profile=profile
)
review_order = out["estimated_mpvpe_mm"].argsort(descending=True)
```

The CLI accepts `--auto --sequence smooth --quality-profile quality-profile.json` and writes the estimate to each frame's JSON. The profile is optional and also works with timed `sequence="shape"` inputs. The estimate ranks review priority using camera disagreement, coverage and motion at initialization. Higher values suggest closer review. It is distinct from both measured accuracy and the residual to the fused input (`mean_error_mm`). Scoring leaves the fit and MANO45 export unchanged. Contact refinement is a separate option.

Supply your own JSON calibration with `fields` ordered as in `manoify.temporal.QUALITY_FIELDS`, five-element arrays `mean`, `sd` (positive), `coef`, and scalar `offset`. The estimate is `exp(offset + ((log1p(features) - mean) / sd) @ coef)`. Validate calibration for your inputs, camera coverage and sampling rate. Dataset-trained coefficients are excluded from the package.

### Explicit sources

Load your licensed MANO model once. Pass a same-side batch of predictions to `manoify.fit`. Upstream networks and detectors run separately.

```python
import json
from pathlib import Path
import manoify

model = manoify.Mano("models/MANO_RIGHT.pkl", pose_dim=45)
data = json.loads(Path("examples/hand3d.json").read_text())
result = manoify.fit(
    data, source="joints3d", model=model, solver="lm", pca_init_steps=15
)
mesh = result["vertices_m"]
params = manoify.export_mano45(model, result)
```

The Python `source` and CLI `--source` accept the same names. Include `side` in CLI JSON. Call `adapt_input(data, source=..., side="right")` to inspect the normalized solver input. The original `fit(model, points, camera)` API still works.

* `hamer` and `wilor` take the upstream `pred_vertices` batch in metres, in MANO order. The default output uses model space. Set `frame` in the input to `crop_camera` to add `pred_cam_t` before any reflection. For left hands specify `mirror_x` explicitly, true for raw predictions on horizontally flipped crops and false for predictions already restored. Keep full-image camera conversion upstream.
* `mediapipe` takes a single-hand Tasks result or batched `hand_world_landmarks` in hand-centred metres. Select the correct side first. `mediapipe2d` takes batched normalized `hand_landmarks`, `image_size` as [width, height] and matching `camera` intrinsics. Only x and y are used.
* `interhand` takes 42-point `world_coord` in mm and `joint_valid` for one or more frames. `umetrack` takes decoded `joints_3d` in source order (20 points or 21 including the extra palm point) and `unit`. The missing thumb base is masked.
* `joints2d`, `joints3d`, `mesh` and `surface` use the existing image, metric skeleton, indexed MANO and anchored surface schemas below. Use the corresponding solver options. All source-based calls return `vertices_m` along with the solver parameters and diagnostics.

The examples use synthetic data and a procedural skeleton. White rings mark observations. The colored lines show the fit, including a hidden ring-finger joint. The last panel rotates the hand by 57 degrees.

## Offline sequences

Pass a batch of at least two metric frames of **one person, one hand side and one skeleton convention**. With a native MANO model, call `manoify.fit(data, source="joints3d", model=model, sequence="offsets")` or add `--sequence offsets` to the CLI. This needs no paired labels. Each frame must have three non-collinear palm observations. Use different poses for better coverage. No temporal smoothing is applied.

* `shape` shares ten shape coefficients. `offsets` also estimates a shared 21 × 3 array of landmark displacements in metres. Wrist and knuckles follow the palm, other points follow their parent bones. Default settings use 30 LM steps including initialization, prior weight 10 and offset weight 0.25.
* With `sequence="shape"`, a model built with `joint_regressor=...` reports `joints_m` in that landmark convention. Replaying MANO45 with a native model recovers the mesh and native landmarks. Local offsets and contact refinement require native MANO joints.
* In offsets mode, `joints_m` stays native. `observation_joints_m` includes the displacements and is used to compute the input residual. The CLI writes one `offsets_m.json` per sequence. A lower landmark residual can coexist with a worse mesh. Independent fitting remains the default.
* Optional contact refinement runs after the shared fit and needs 45D MANO and a separate training pose prior.

## Convert a different hand topology

Supply a complete triangular mesh and aligned 3D joint anchors. JSON fields are `side`, `unit`, `vertices` [B,V,3], `faces` [F,3] (zero-based triangles shared across the batch) and `joints_3d` [B,21,3 or 4]. Use `joint_map` for another joint order. Keep one side and topology per batch, with consistent triangle winding. The solver needs anatomical anchors and does not reconstruct missing parts of scans.

```bash
python -m manoify surface.json --mano models/MANO_RIGHT.pkl --out runs/surface --export-mano45 --obj --preview
```

```python
from manoify import Mano, fit_surface, export_mano45

model = Mano(path, pose_dim=15)
result = fit_surface(model, vertices, faces, joints_3d, unit="m")
params = export_mano45(model, result)
```

The CLI uses 15 pose components, 180 Adam steps on anchors, then 100 joint and surface steps. `--steps` changes the second stage. The symmetric surface term mixes nearest-vertex and tangent-plane distances. In Python, `surface_weight` defaults to 4. The weighted anchor residual (`mean_error_mm`) and bidirectional mean nearest-vertex distance (`chamfer_mm`) measure agreement with the input. Use a separate reference to evaluate reconstruction accuracy.

With paired training meshes, learn a [778,V] affine map using `W = calibrate_surface(source_train_m, mano_train_m)`, then call `fit_mesh(Mano(path, pose_dim=45), W @ source_new_m)` for NumPy inputs. This option requires identical source topology, side and vertex order across training and inference. Validate on separate subjects.

### Regional calibration from paired meshes

For one source topology and side, train on aligned mesh pairs in metres. Use multiple subjects and poses. Supply nonnegative source [V,R] and target [778,R] weights with unit row sums. Align the anatomical columns first. The example uses the MANO order of wrist/palm followed by index, middle, little, ring and thumb, each with three segments from base to tip. Each region needs at least three non-collinear representative source vertices.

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

Inference needs [B,V,3] NumPy source meshes in the calibrated order. No input joints are required. The calibration file includes a centered template from the first source example and trained coefficients. Keep it with the local training data. Use held-out subjects to evaluate the final MANO reconstruction. The ridge scales are `palm_ridge_mm` and `local_ridge_mm`. The local contribution `blend` accepts one fraction or one per region.

### Optional wrist cropping

For input meshes extending into the forearm, pass `--wrist-crop` or `fit_surface(..., wrist_crop=True)`. This option defaults to off. A sigmoid at the wrist with scale 4% of palm length downweights forearm correspondences in both directions. Direction comes from the wrist and at least three visible non-thumb knuckles. Missing or degenerate anchors leave the weights unchanged. All vertices are retained and `chamfer_mm` still measures the full meshes. Check the effect separately when using a calibrated joint regressor.

## Recover parameters from registered meshes

Supply JSON with `side`, `unit` (`m` or `mm`) and `mano_vertices` of shape `[B,778,3]`. Verify hand side and exact MANO vertex order upstream. Matching vertex counts alone cannot establish correspondence.

```bash
python -m manoify registered.json --mano models/MANO_RIGHT.pkl --out runs/inverse --export-mano45 --obj --preview
```

For independent registered meshes, this example limits each local joint update to 0.5 radians and exports equivalent principal rotations.

```python
from manoify import fit_mesh, export_mano45

result = fit_mesh(model, vertices, unit="m", max_pose_step=0.5)
params = export_mano45(model, result, principal=True)
```

The CLI equivalent is `--max-pose-step 0.5 --export-mano45 --principal`. The step limit covers PCA initialization, full-pose fitting and retries. For existing fits, use `principal=True` on its own. Export adds the hand mean, wraps each rotation vector along its axis to a length at most π and subtracts the mean. The original fit and shape stay unchanged. Rotations near π can still jump between frames.

For data with a known shape range, use `shape_limit=L` in `fit_mesh` or `--shape-limit L`. Only rows with a coefficient outside [−L, L] get up to 10 additional bounded LM steps from the clipped solution. Check the residuals since a tighter range can reduce fidelity. Both solver options apply to independent registered meshes and default to off. Principal export affects MANO45 only. Per-frame diagnostic files retain the solver parameters.

With a shape limit, the result and per-frame diagnostics retain the original peak absolute coefficient `shape_peak_before_refit` and vertex residual `error_before_refit_mm`. Compare the peak with L to identify refitted rows. Use `mean_error_mm - error_before_refit_mm` to measure any increase in the final residual, including contact refinement if enabled.

`fit_mesh(Mano(path, pose_dim=45), vertices, unit="m")` uses all vertices. The default 20 LM steps split evenly between PCA and full pose. A coherent segment offset above 1 mm triggers one extra attempt from the mean pose. The solver keeps the lower objective. Here `mean_error_mm` measures mean vertex distance to the input.

Add `--export-mano45` to any MANO fit to write `mano45.json`. The batched `manoify.mano45.v1` format stores 45 axis-angle offsets from the hand mean in radians, 10 shape coefficients, a 3×3 rotation and native wrist position in metres. Keep the source model version and coordinate frame with your data.

```python
from manoify import Mano, export_mano45, fit_mesh, replay_mano45

model = Mano(path, pose_dim=45)
params = export_mano45(model, fit_mesh(model, vertices))
mesh = replay_mano45(model, params)["vertices_m"]
```

## Fit metric 3D observations

For other 3D skeletons, add a `joint_map` array to the input or call `map_joints_3d(joints, joint_map)`. Each of the 21 target slots lists a distinct zero-based source index, or `-1` for missing data. The input can then have N joints. Mapping changes order and visibility only. Calibrate different anatomical definitions separately.

Use [hand3d.json](../examples/hand3d.json) for the CLI. Supply `side`, `joints_3d` and an explicit `unit` of `m` or `mm`. Omit `points` and `camera`. In Python, the unit defaults to metres.

```python
import json
from pathlib import Path
from manoify import Mano, fit_3d

batch = json.loads(Path("examples/hand3d.json").read_text())
model = Mano("models/MANO_RIGHT.pkl")  # or Skeleton("right") for a dry run
out = fit_3d(model, batch["joints_3d"], unit=batch["unit"])
print(out["mean_error_mm"].tolist())
_, local_vertices = model.geometry(out["pose"], out["shape"])
vertices_m = local_vertices @ out["rotation"].mT + out["translation_m"][:, None]
```

Use shape B × 21 × 3 for XYZ, or append a confidence in [0,1] as the fourth channel. Keep coordinates finite and use zero confidence for missing joints. The palm needs at least three non-collinear observations among joints 0, 5, 9, 13 and 17. Use one side per batch. Joint 0 is the wrist. The thumb, index, middle, ring and little finger each have four consecutive joints from base to tip.

The solver initializes orientation from the palm, estimates translation by reweighted least squares and fits rotation, pose and shape with a robust 3D loss. Scale is determined by the model and its shape parameters. Inputs can be wrist-relative or global. Outputs use the same axes and origin, in metres. `mean_error_mm` is the confidence-weighted mean Euclidean error of observed joints. It does not measure hidden-joint accuracy. In a [256-hand reconstruction test](../benchmarks/README.md), fitting all 21 reference points gave 1.69 mm mean joint error. Hiding all fingertips resulted in 6.98 mm error at those missing points.

### Batched Levenberg–Marquardt for 3D

Use `fit_3d(model, xyz, solver="lm")` or `--solver lm` for 15 steps on CPU or CUDA. Each hand has independent damping and step acceptance. The solver computes central differences in batches of up to 256 hands. Adam remains the default. Both use the same confidence mask, robust residual and pose and shape penalties.

For complete FreiHAND evaluation landmarks, use the posed-vertex regressor and the dataset's tip indices. A 30-component PCA fit can initialize a full pose fit.

```python
model = Mano("models/MANO_RIGHT.pkl", joint_convention="freihand", pose_dim=45).cuda()
out = fit_3d(model, xyz_m, solver="lm", pca_init_steps=15, steps=15)
```

The equivalent flags are `--device cuda --solver lm --joint-convention freihand --pose-dim 45 --pca-init-steps 15 --steps 15`. The preliminary steps are additional and replace a caller-supplied warm start. Choose one initialization method. Dimensions 1–44 use PCA. At 45, the pose contains 15 axis-angle offsets from the MANO mean, in radians. Replay with the same dimension and convention. The default `mano` uses kinematic joints and smplx tips. Use the convention of the **input landmarks**.

The two-stage fit achieved **0.784 mm mean vertex error** on a [256-hand development subset](../benchmarks/README.md) using reference 3D points. Missing tips and mismatched skeletons can increase error substantially. RGB inference is evaluated separately.

### Specify fingertip vertices

For a skeleton with 16 native MANO joints and a different fingertip convention, pass five distinct zero-based vertex indices in thumb, index, middle, ring and little finger order. These indices were checked on right-hand [DexYCB](https://dex-ycb.github.io/) samples.

```python
from manoify import Mano

model = Mano("models/MANO_RIGHT.pkl", tip_vertices=[745, 317, 444, 556, 673])
```

The CLI equivalent is `--tip-vertices 745 317 444 556 673`. This option requires native joints and is incompatible with the FreiHAND convention and custom regressors. Replaying fixed parameters gives the same mesh. Keep the indices to reproduce the same landmarks and verify them separately for other sources and hand sides.

### Calibrate a different landmark definition

If you have a separate set of paired MANO meshes and 3D measurements, you can learn where those measurements lie on the posed mesh. Both arrays must use metres, the same coordinate frame per pair and the same hand side. Use diverse hands and poses. Validate on separate sequences before adopting the mapping.

```python
import numpy as np
from manoify import Mano, calibrate_regressor, fit_3d

# Calibration arrays have shapes [N,778,3] and [N,21,3 or 4].
reg = calibrate_regressor(train_vertices_m, train_joints_m)
np.save("landmarks.npy", reg)
model = Mano("models/MANO_RIGHT.pkl", joint_regressor=reg).cuda()
out = fit_3d(model, new_joints_m, solver="lm", steps=30, prior_weight=10)
```

Each row uses the 32 nearest vertices averaged over calibration examples, with a 5 mm ridge scale. The coefficients sum to one and can be negative. Optional confidence in column four weights each pair. Every landmark needs observations. The output wrist, translation and joints follow the supplied convention. Save the same matrix for replay.

For the CLI, use `--regressor landmarks.npy --solver lm --steps 30 --prior-weight 10` with a 3D input and `--mano`. The matrix replaces `--joint-convention`. The optional prior multiplier scales both pose and shape penalties for 3D Adam and LM, including PCA initialization. The default is 1. A higher value can help with noisy measurements but can bias clean fits. Calibration from a short clip can hurt on another person. No calibration data or matrix is bundled.

### Optional contact refinement for metric MANO fits

Omit both flags to keep the existing fitting path. Each contact mode selects 45D MANO offsets. Supply a local N × 45 NumPy array of representative same-side training offsets from the MANO hand mean in radians, excluding the wrist rotation. Use at least two samples. Training data and MANO assets are external.

- `standard` runs one directional penetration-depth pass.
- `annotation` retries remaining intersections with a local signed distance field (SDF) from the same input fit. It substitutes only fully cleared retries.

```bash
python -m manoify examples/hand3d.json --mano models/MANO_RIGHT.pkl --solver lm --training-poses training.npy --contact-mode standard --out runs/standard
python -m manoify examples/hand3d.json --mano models/MANO_RIGHT.pkl --solver lm --training-poses training.npy --contact-mode annotation --out runs/annotation
```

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

Reuse the prior across batches. Each pass takes up to five steps with a 0.25 mm target gap and a 1 mm cap on mean vertex displacement per hand from the incoming fit. Shape and wrist transform remain fixed. `crossing_before_mm` and `crossing_after_mm` measure total intersection line length. Residual crossings are possible. The reported `objective` scores the returned pose with the original metric, excluding contact penalties. To refine existing 45D fits directly, use [refine_contacts](../manoify/surface.py). Keep the model and tensors on the same device.

## Fit image landmarks

![Perspective fit with a rotated skeleton](../examples/preview.png)

Use the [sample JSON](../examples/hand.json) as a template. Keep the batch dimension even for one hand. Each batch contains a single handedness.

| Key | Format |
| --- | --- |
| `side` | Anatomical `right` or `left` |
| `camera` | One `[fx, fy, cx, cy]` in pixels per hand, adjusted for any cropping or resizing |
| `points` | B × 21 × 2 for pixels or B × 21 × 3 for pixels and confidence from 0 to 1 |
| `initial_pose` | Optional B × 30 MANO PCA coefficients or B × 20 skeleton angles |

Order the points from wrist (0), then thumb (1–4), index (5–8), middle (9–12), ring (13–16) and little finger (17–20). Each digit runs from base to tip. Use `[0, 0, 0]` for hidden landmarks. Include the wrist and at least three of the four non-thumb base joints. Supply finite numbers throughout.

### Python example for image landmarks

```python
import json
from pathlib import Path
from manoify import Skeleton, fit

batch = json.loads(Path("examples/hand.json").read_text())
model = Skeleton(batch["side"])  # or Mano("models/MANO_RIGHT.pkl")
result = fit(model, batch["points"], batch["camera"])
print(result["mean_error_px"].tolist())
```

The API returns batched tensors. The CLI writes one JSON per input in order, starting with `hand-0000.json`. Choose a separate output folder for each run. Existing files with matching names are replaced.

- For image fits, `joints_m` uses camera coordinates with X right, Y down and positive Z forward.
- `projected_px` includes predictions for hidden joints. `mean_error_px` is the confidence-weighted mean Euclidean pixel distance.
- `rotation` maps wrist-relative column vectors to output axes. For row vectors, use `local @ rotation.T + translation_m`. The wrist sits at `translation_m`.
- `pose` and `shape` reproduce the fit with the same model. MANO defaults to 30 PCA coefficients and 10 betas. The example rig uses spread and three relative bend angles in radians per digit, with an empty shape vector.

## Image fitting and limits

When `points` and `camera` are present, an optional `joints_3d` array is a relative 3D guide. Translation and overall scale of the guide are discarded. Use the metric entry point above to preserve absolute measurements.

An [experimental RGB benchmark](../benchmarks/README.md) compares geometric initialization with optional 3D predictions. Use the geometric default for the demonstrated RTMPose pipeline. The 3D guide increased average joint error on the paired subset.

A weighted plane fit estimates the palm from the wrist and knuckles. The solver considers both signs of palm tilt, then refines both with full perspective projection. Each candidate optimizes a rotation, wrist position and articulation. MANO also adjusts shape. A robust pixel loss scaled by palm size and a quadratic parameter penalty determine the winning candidate for each item.

Depth depends on the hand model and camera calibration. A small pixel error can coexist with reversed finger depth, implausible bends or intersections. The solver processes frames independently. It has no image detector, temporal model or contact constraints. Check the rotated view before using a fit.

## Verify

To check existing MANO fits for joint range, axial rotation and surface crossings, run `python -m benchmarks.kinematics runs/mesh models/MANO_RIGHT.pkl runs/kinematics.json` from the source checkout. See [screening thresholds and limitations](../benchmarks/README.md).

```bash
python -m unittest discover -s tests -v
```

Set the environment variable `MANO_FILE` to a trusted local model path to include the optional geometry test. The core tests cover masking, mixed batches, reprojection, pose replay, left-hand initialization and CLI output.
