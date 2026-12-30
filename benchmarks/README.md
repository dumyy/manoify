# Hand fitting benchmarks

## Recompute the report

From the source root with NumPy installed, run

```bash
python -m benchmarks.report --out runs/report.json
```

This offline command recomputes the main [report](../docs/paper/Manoify.md) tables and the AnyHand comparison from [scalar measurements](measurements/). It needs no images, network, GPU, model files or prediction cache. To verify inference itself you still need the original data, preprocessing, weights and matching predictions. Other historical experiments below have separate inputs.

| Measurement files | Unit of observation | What the columns measure |
| --- | --- | --- |
| hamer, wilor, graphormer, mobrecon | 48 images per adapter | PA vertex errors for frozen, rerun and converted surfaces, then wrist-relative shifts between successive stages |
| graphormer_tta | 3,960 paired images | PA vertex errors with proper rotations and with reflections allowed (`_o`), displacement from the input (`_shift`) and wrist-relative reference error (`_wrist`) |
| wilor_refine | 3,960 paired images | PA vertex errors before replay, after replay and after 2D refinement, plus displacement at each step |
| dexycb | 200 sequences, 13,016 instants | Counts and sums of wrist-relative joint and vertex errors. Divide total error by total instants. Fallback counts instants with fewer than 2 detections. |
| hamer_checkpoints, wilor_checkpoints | 3,960 paired images each | PA joint and vertex errors, aligned F-scores at 5 and 15 mm, and vertex error after replay |

Errors and shifts use mm. F-scores are fractions. Within each file one row keeps all stages paired. Rows are sorted independently, so cross-file joins by position are invalid. Counts use strict thresholds on unrounded differences. The checkpoint and refinement experiments use separately recorded WiLoR baselines.

## Rebuild measurements from local archives

These optional commands accept **prepared research archives**. File names below illustrate the expected layout. Use a separate directory for regenerated measurements.

```bash
python -m benchmarks.measure paired --reference ref.npz --graph graph.npz --wilor wilor.npz --replay replay.npz --out runs/measures
python -m benchmarks.measure dex --errors errors --observations inputs.npz --out runs/measures
python -m benchmarks.measure checkpoints --folder checkpoints --out runs/measures
```

Each NPZ must contain matching, unique, one-dimensional `ids` in the same order within its experiment. Use non-object arrays.

- **paired** reads `v` (N × 778 × 3) and `j` (N × 21 × 3) in meters, wrist first, from the reference and replay. Graph uses those keys prefixed with `base_`, `mesh_`, `points_`. WiLoR uses `base_`, `ua_` (refinement). All surfaces require matching MANO vertex order.
- **dex** reads `sequence/instant` IDs and an N × 8 binary `hit` mask. Files `matched.npz`, `mesh-fusion.npz`, `mesh-shared.npz` and `mesh-smooth.npz` each supply per-instant `j` and `v` errors in mm.
- **checkpoints** reads `{hamer,wilor}-{original,anyhand}-replay.npz`. Arrays `raw` and `rep` contain N × 4 scores in PA-J, PA-V, F5, F15 order.

To recompute a complete report with replacements, copy the other CSVs (including the four 48-image adapter runs) into the same directory and pass `--measurements runs/measures` to `benchmarks.report`. See [predictor evaluation](../docs/predictors.md#compare-stages) for new inputs.

The [source tree](../README.md) and source distribution include these scripts. The wheel includes the evaluation library and a small synthetic example. From outside the checkout, run `python -m manoify.examples.compare --out runs/comparison`. Inspect `report.json` for coverage and errors. For dataset experiments and the full test suite, run commands from the source root. See [the reported results](../docs/benchmark.md#paired-conversion) for the two alignment conventions and the limits of reproducing historical runs.

Start with the [dataset-independent protocol](../docs/evaluation.md). Run `python examples/compare.py` from the checkout after installation. For a local dataset, export one prediction archive per method using `--save-npz` or `manoify.evaluate.save_predictions`. Keep references separate until scoring. The older dataset-specific experiments below have their own sample selection and alignment rules.

## Screen MANO poses and meshes

Run from the source checkout after fitting a batch. Use a new output filename and the same trusted MANO model. The command reads only the local hand JSON files in the specified folder.

```bash
python -m benchmarks.kinematics runs/mesh models/MANO_RIGHT.pkl runs/kinematics.json --device cuda
```

Omit the device flag for CPU. Each hand must have a matching side, pose dimension and ten shape coefficients. The checks use local rotations and intrinsic mesh geometry. They do not need the input camera or any reference labels.

- `angles_deg` follows index, middle, ring, little finger order. Each contains MCP, PIP and DIP rows of flexion, lateral motion and axial rotation. The axes follow each shaped rest finger and the palm plane. The screen uses intrinsic XYZ rotations. The thumb is included in mesh checks only.
- `range_count` counts joints outside flexion intervals [−45,110], [−30,135], [−35,95] degrees or absolute lateral limits 35, 20, 20 degrees respectively. `large_twist_count` uses absolute axial rotation above 30 degrees. `twist_check_deg` provides swing–twist roll for comparison. These are review thresholds for model parameters. They have no clinical interpretation.
- `crossings_mm` records the summed surface intersection length per pair of regions. Faces are assigned by aggregate MANO skinning weights. The detector skips faces within two mesh edges, coplanar overlap and tangencies. The length is different from penetration depth. The frame count for finger crossings excludes palm pairs.

Compare methods with the same thresholds and mesh topology. A lower flag rate alone does not establish fidelity to an actual hand. The local checks have been exercised on right hands.

## Experimental self-collision refinement

From the source checkout, use the same vertex regressor, right-hand model and coordinate system as the input fit. This optional pass leaves the shape and wrist transform fixed. All inputs below are batched float32 tensors on one device.

```python
from benchmarks.collision import refine

# model is Mano(..., pose_dim=45, joint_regressor=regressor)
# For a 30-component fit, expand with pose30 @ model.initial_basis.
pose, before, after = refine(model, pose45, shape, rotation, wrist, observations)
vertices = model.geometry(pose, shape)[1] @ rotation.mT + wrist[:, None]
```

Use axis-angle offsets from the model mean (B × 45), shape (B × 10), world rotation (B × 3 × 3), wrist position in metres (B × 3), and observations (B × 21 × 4, finite XYZ in metres followed by a nonnegative weight). Use zero weight for missing landmarks. The regressor must follow the observation order with the wrist first.

`before` and `after` give lengths in mm in `benchmarks.kinematics.PAIRS` order. Only intersecting frames undergo up to five local pose updates. The method estimates one separation axis per intersecting region pair and rechecks the decoded surface. It rejects new region pairs, increases in total crossing length and mean vertex displacements above `max_move_mm` (default 1 mm per frame). This limit controls displacement from the incoming fit. Reference error, individual vertex motion and joint angles may still increase. Residual crossings are possible, particularly for folded hands.

### Joint refinement

To include kinematics and landmark residuals at every contact update, fit a prior once on a separate set of representative training poses. Supply a float32 N × 45 tensor of same-side MANO offsets from the model mean, in radians on the model device.

```python
from benchmarks.joint import fit_prior
from benchmarks.collision import refine

prior = fit_prior(model, training_offsets, scale=0.45)
pose, before, after = refine(
    model, pose45, shape, rotation, wrist, observations, joint_prior=prior
)
```

The prior models four fingers' swing, twist, lateral motion and PIP–DIP coupling, with scales estimated on the training poses. The thumb participates in landmark and contact residuals. The solver relinearizes the mesh, preserves the most recent supporting plane for each intersecting region pair, and checks trial steps against the current joint objective. The same final displacement and surface checks apply. The standard staged pass remains available by omitting `joint_prior`. Compare surface crossing frequency, crossing length and reference error separately.

#### Adaptive residual weights

For the experimental adaptive pass, start with a unit-scale training prior. The rule supplies the full scale at each iteration.

```python
from benchmarks.joint import adaptive_weights, twist_weights

prior = fit_prior(model, training_offsets, scale=1.0)
pose, before, after = refine(
    model,
    pose45,
    shape,
    rotation,
    wrist,
    observations,
    joint_prior=prior,
    weight_rule=adaptive_weights,
)
```

`adaptive_weights` increases each residual scale from 0.55 to 1.30 as its absolute standardized deviation goes from zero to 1.5. To protect twist during contact correction, `twist_weights` uses a separate scale for axial rotations and relaxes the other terms when crossing lines are long. Crossing length is a surface measure, not an estimate of depth. Neither mode needs reference meshes at inference. Omit the rule for a fixed prior.

#### Local surface constraints

Use a full 45D MANO fit with the same landmark regressor and training-only prior as above. The two experimental queries use the joint solver.

```python
from benchmarks.surface import depth, sdf

prior = fit_prior(model, training_offsets, scale=0.8)
pose, before, after = refine(
    model,
    pose45,
    shape,
    rotation,
    wrist,
    observations,
    joint_prior=prior,
    surface=depth,
    margin=0.25,
)
```

Replace `depth` with `sdf` to query the nearest opposing triangle at vertices and inside crossed edges. Signs come from local outward face normals. Open region boundaries make this a local signed-distance approximation. The directional `depth` query finds the largest overlap of opposing triangles along a local separation axis, including intersections between projected edges. Both queries update the contact points between steps. The solver penalizes the squared shortfall below the margin in millimetres. It checks actual mesh crossings when selecting the result. The margin is a local target, with no guaranteed final clearance.

For a second attempt on frames with residual intersections, call
`benchmarks.surface.refine_with_retry(model, pose45, shape, rotation, wrist, observations, prior)`.
It runs the depth solver and retries unresolved frames from their original poses using the local SDF. Only fully cleared retries replace a depth result. The extra solve applies to a subset of the batch. Returns the same three tensors as `refine`.

## Reconstruct MANO from metric 3D joints

This test uses known 3D landmarks to measure fitting error. The RGB experiment below starts from images. The numbers answer different questions.

Use a [FreiHAND v2 evaluation archive](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) containing `evaluation_xyz.json`, the 3,960 matching reference meshes as a JSON array in metres and a trusted local right-hand MANO file. Run from the checkout root.

```bash
python -m pip install ".[mano]"
python -m benchmarks.fit_3d local/frei.zip local/vertices.json models/MANO_RIGHT.pkl local/metric --device cuda
```

Omit `--device cuda` for CPU. The output contains summary and per-image errors. We used PyTorch 2.4.1 with CUDA, smplx 0.1.28, 180 Adam steps, 30 pose and 10 shape coefficients. Both conditions use the same 256 development IDs from `numpy.linspace(32,3959,256,dtype=int)` in a single batch. Each hand has an independent shape. No reference mesh, image or camera parameters enter the solver.

| Observations | Visible joints | All joints | P90 per hand | Fingertips | Mesh vertices |
| --- | ---: | ---: | ---: | ---: | ---: |
| 21 joints | 1.69 | 1.69 | 2.60 | 1.00 | 3.14 |
| 16 joints, tips hidden | 1.54 | 2.84 | 3.78 | 6.98 | 4.13 |

All distances are in mm in the original coordinate frame, without alignment. P90 uses the mean over 21 joints per hand. The hidden-tip run zeroes both coordinates and weights for indices 4, 8, 12, 16 and 20. Only evaluation sees those targets. These numbers describe reconstruction on this subset with one joint convention and mesh topology. Accuracy may differ for other datasets or missing landmarks.

### Solver and landmark conventions

Run the two-stage configuration on the same development subset with

```bash
python -m benchmarks.fit_3d local/frei.zip local/vertices.json models/MANO_RIGHT.pkl local/lm --device cuda --joint-convention freihand --solver lm --pose-dim 45 --pca-init-steps 15 --steps 15
```

The FreiHAND convention regresses joints from **posed** vertices and uses tip indices 744, 320, 443, 555 and 672. The default uses MANO kinematics and smplx tips. Each row measures the mean Euclidean distance over 778 corresponding vertices per hand, in mm without alignment. P90 and the strict threshold count use these per-hand means.

| Input and convention | Solver | Pose dimensions | Mean | P90 | Hands below 1 mm |
| --- | --- | ---: | ---: | ---: | ---: |
| All, default | Adam 180 | 30 | 3.143 | 4.481 | 0 |
| All, default | LM 15 | 30 | 3.220 | 4.615 | 0 |
| All, FreiHAND | Adam 180 | 30 | 1.514 | 1.999 | 21 |
| All, FreiHAND | LM 15 | 30 | 1.101 | 1.533 | 152 |
| All, FreiHAND | LM 30 | 40 | 0.964 | 1.251 | 191 |
| All, FreiHAND | LM 30 | 45 | 2.108 | 4.412 | 90 |
| All, FreiHAND | LM 15 + 15 | 30 → 45 | 0.784 | 1.161 | 196 |
| Hidden tips, FreiHAND | LM 15 + 15 | 30 → 45 | 1.593 | 2.455 | 31 |

The first stage estimates a PCA pose. The second uses that pose in the full axis-angle parameterization and reinitializes shape and orientation. We selected the configuration on these same 256 examples. With all points the joint error was 0.117 mm, while hidden fingertips had 3.601 mm error in the masked run. More degrees of freedom can hurt on sparse or inconsistent input. These are local development results, with no claim of generalization to unseen images.

## RGB hand fitting

This experiment asks whether the same 2D observations yield better 3D joints when a monocular prediction guides fitting. It is a subset comparison, not an official leaderboard result.

## Reproduce from a checkout

Use Python 3.11. The inference step needs MediaPipe, OpenCV and ONNX Runtime. Fitting and scoring use the local checkout with the optional MANO dependencies. They can use separate environments. Run the commands from the checkout root so that `python -m` sees the current solver.

1. Get the [FreiHAND v2 evaluation set with annotations](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html), the [MediaPipe Hand Landmarker task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) and the [RTMPose Hand ONNX archive](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip). Place them under `local/` using the names below. Use a trusted, separately obtained right-hand MANO file. Follow each provider's terms. FreiHAND is for non-commercial research.
2. For inference, this run used MediaPipe 1.5.0, ONNX Runtime 1.32.0 and OpenCV 5.1.0 on CPU. For fitting it used PyTorch 2.16.0 CPU, NumPy 2.4.6, smplx 0.1.28 and SciPy 1.17.1.

```bash
python -m pip install mediapipe onnxruntime opencv-contrib-python
python benchmarks/predict.py --archive local/frei.zip --task local/hand.task --rtm local/rtm.zip --split test --out local/test.json
python -m pip install ".[mano]"
python -m benchmarks.refine --predictions local/test.json --mano models/MANO_RIGHT.pkl --out local/test.npz
python benchmarks/score.py --archive local/frei.zip --predictions local/test.json --fits local/test.npz --out local/scores.json
```

The archive is read directly. Only the final scoring step accesses reference joint coordinates. The pilot uses indices 0–31. The separate test subset uses `numpy.linspace(32,3959,256,dtype=int)`. The index sets have distinct images, but they are from the same dataset. They do not establish subject independence or exclude pretraining overlap.

## Protocol

- Both predictors see the same 224 × 224 RGB crop, without reference boxes. MediaPipe uses image mode, one hand and default thresholds. The 3D stream uses its world landmarks, the 2D stream uses image coordinates. RTMPose sees the whole crop resized to 256 × 256. SimCC maxima are decoded at split ratio 2. The smaller of the X/Y peak scores is divided by the hand's maximum score and clipped to [0.05, 1].
- All fits use the supplied intrinsics, a right-hand MANO model, 30 PCA coefficients, 10 shape coefficients, and 180 Adam steps. The default tries two tilt signs. The guided version starts from one 3D palm rotation and solves camera translation by least squares. Centering and RMS normalization remove the 3D predictor's translation and scale. For the first 60 steps, the relative 3D penalty has weight 1 alongside the image loss. For the last 120 steps its weight is either 0 (initialization) or 0.15 (continued guidance). This compares two pipelines with different numbers of candidate solves, not an isolated test of the first rotation.
- To try your own predictions, pass `joints_3d` in the CLI JSON or Python API with shape B × 21 × 3 in camera axes and the same joint order as the pixels. Use `--guide-weight 0` or `guide_weight=0` for initialization only. Missing 3D input keeps the original solver. The scalar `objective` is for comparing solutions with identical final targets, weights, model and penalties.
- Selection compares the geometric and initialization-only candidates on the same final RTMPose objective. Missed detections keep the geometric result. There is no reference-based selection.
- MPJPE subtracts each wrist and averages Euclidean distances over all 21 joints. Tip error uses indices 4, 8, 12, 16 and 20. PA-MPJPE allows uniform scaling, proper rotation and translation. P90 refers to per-image MPJPE. All distances below are millimetres.

## Results

MediaPipe detected 234 of 256 images. The paired comparison uses those same 234 throughout.

| Source and fit | MPJPE | P90 | Tips | PA-MPJPE |
| --- | ---: | ---: | ---: | ---: |
| MediaPipe world landmarks | 42.25 | 71.69 | 54.16 | 16.42 |
| MediaPipe 2D, geometric | 34.76 | 73.42 | 48.45 | 10.75 |
| MediaPipe 2D, 3D initialization | 34.14 | 63.26 | 46.20 | 12.36 |
| MediaPipe 2D, continued guidance | 35.28 | 64.42 | 47.41 | 12.68 |
| RTMPose 2D, geometric | 16.38 | 23.18 | 23.44 | 7.83 |
| RTMPose 2D, 3D initialization | 27.87 | 57.77 | 37.82 | 11.52 |
| RTMPose 2D, continued guidance | 32.51 | 61.44 | 43.63 | 12.14 |
| RTMPose 2D, candidate selection | 16.37 | 23.18 | 23.36 | 7.81 |

Selection chose the 3D start twice. It improved one image and hurt the other. The paired mean difference was −0.012 mm with a descriptive 95% image-bootstrap interval of [−0.050, +0.014] mm. Across all 256 images, geometric fitting averaged 16.79 mm and selection 16.78 mm. The extra predictor and fit do not justify changing the default here. No other 3D predictor, temporal smoothing or multiview evidence was evaluated.

## References

- Zimmermann et al., [FreiHAND: A Dataset for Markerless Capture of Hand Pose and Shape from Single RGB Images](https://lmb.informatik.uni-freiburg.de/projects/freihand/), ICCV 2019.
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python) and [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose).
- [MANO and smplx usage](../docs/fitting.md#set-up-mano).
