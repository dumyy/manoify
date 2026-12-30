# Manoify — A Unified MANO Fitting and Hand Annotation Framework

[中文说明](README.zh-CN.md) · [Fitting guide](docs/fitting.md) · [Workbench](docs/workbench.md) · [Architecture](ARCHITECTURE.md) · [Benchmarks](docs/benchmark.md) · [Changes](CHANGELOG.md)

Manoify turns hand keypoints, meshes and network predictions into editable MANO annotations. Fit new observations or replay existing MANO parameters directly.

```text
RGB images or video → Optional predictors
                      ├─ RTMPose                 → 2D keypoints
                      ├─ A2J-Transformer+        → 3D joints
                      ├─ MobRecon / Graphormer   → Mesh
                      └─ HaMeR / WiLoR           → MANO parameters

Predictions or imported data
  ├─ 2D keypoints + camera    → Reprojection fitting
  ├─ 3D joints                → 3D joint fitting
  ├─ Registered mesh          → Vertex fitting
  ├─ Other mesh + anchors     → Surface fitting
  └─ Native MANO parameters   → Direct replay
             ↓
Manoify · Optional refinement
  ├─ Single frame   → Joint limits and self-collision
  ├─ Multi-view     → Fuse calibrated observations
  └─ Sequence       → Shared shape and temporal consistency
             ↓
MANO45 → Pose · Shape · Rotation · Translation
       → Mesh · 21 joints
       → Inspect · Edit · Export · Replay
```

## Start here

From the source root in a Python 3.10+ virtual environment, run the offline CPU example.

```bash
python -m pip install .
python examples/compare.py --out runs/comparison
```

Inspect `runs/comparison/fit/hand-0000.png` and `runs/comparison/report.json`. This example uses a lightweight skeleton and synthetic joints. It needs no learned weights. For MANO meshes, install `.[mano]` and supply [licensed model files](docs/fitting.md#set-up-mano).

[View the synthetic skeleton example](examples/preview3d.png)

## Choose an input

| What you have | Where to start |
| --- | --- |
| [2D landmarks](examples/hand.json) and camera intrinsics | [Perspective fitting](docs/fitting.md#fit-image-landmarks). Mask missing points. A single image leaves depth ambiguous. |
| [3D joints](examples/hand3d.json) | [Metric fitting](docs/fitting.md#fit-metric-3d-observations) with an explicit unit and joint convention |
| A mesh | Fit [778 registered vertices](docs/fitting.md#recover-parameters-from-registered-meshes) or provide anchors for [a different topology](docs/fitting.md#convert-a-different-hand-topology) |
| Native MANO parameters | [Convert and replay](docs/predictors.md) without fitting again |
| Synchronized cameras | [Fuse calibrated mesh views](docs/fitting.md#synchronized-mesh-views) before optional shared shape and smoothing |
| RGB images or video | [Prepare a predictor](docs/predictors.md) and open the workbench |

With a matching right-hand MANO model, inspect the route that Manoify selected.

```python
import json
from pathlib import Path
import manoify

data = json.loads(Path("examples/hand3d.json").read_text())
model = manoify.Mano("models/MANO_RIGHT.pkl", pose_dim=45)
result = manoify.fit(data, model=model, mode="auto")
print(result["route"])
```

See [automatic selection and explicit sources](docs/fitting.md#unified-prediction-input) for batch shapes, observation weights and coordinate conventions.

## Local annotation workbench

```bash
python -m pip install ".[workbench]"
manoify-workbench --open
```

Set `MANO_DIR` before launch if your licensed models are outside `models/`. Use [the setup guide](docs/workbench.md) for the Windows import check and local model paths. The current source includes changes after the archived 0.9.0rc1 candidate.

- **Video** — Track one hand. HaMeR and WiLoR, including AnyHand variants, supply wrist-relative poses. RTMPose supplies 2D landmarks for reprojection and estimated translation. Shared shape and temporal refinement are optional.
- **Compute** — The workbench prefers CUDA when available. Set `MANOIFY_DEVICE=cpu` before launch to force CPU execution. The inspector shows the device for each model stage.

### Example · A hand grasping an object

```text
RGB video
  ├─ HaMeR or WiLoR (+ optional AnyHand weights) → initial MANO pose and shape
  ├─ RTMPose → 2D landmarks for wrist placement
  └─ TactoHand → contact probability at each hand vertex
         │
         │    Calibrated object data
         │      ├─ Camera intrinsics
         │      ├─ Object mesh → signed distance field
         │      └─ Object-to-camera pose for each frame
         ▼      ▼
Manoify
  ├─ Fit the track → soft 3D targets, shared shape, temporal consistency
  ├─ Place the hand → wrist translation, surface contact, collision penalties
  └─ Lock stable contacts → reduce slip in the object's coordinate frame
         │
         ▼
Camera-space MANO sequence + contact anchors
```

[Video alone](docs/workbench.md#视频手物接触) supports contact prediction and grasp stabilization. [Object-relative refinement](docs/interaction-datasets.md) also needs the calibrated inputs above. RTMPose helps place the wrist while the native 3D prediction guides finger pose.

## Reading the results

On 3,960 FreiHAND images, fitting the same augmented Graphormer predictions directly moved vertices by **0.960 mm** on average. Fitting only their 21 joints moved vertices by **1.845 mm**. The corresponding aligned errors against the dataset reference were **5.972** and **6.009 mm**. These measure different properties. See [paired conversion](docs/benchmark.md#paired-conversion) for alignment and coverage, [evaluation](docs/evaluation.md) for scoring and [benchmark scripts](benchmarks/README.md) for reproduction.

## Contributors

- **dumyy** — Created Manoify in 2020 and leads the project’s design, research direction and evaluation.
- **OpenAI Codex** — AI coding assistant that helped implement fitting and visualization tools, run experiments and prepare the documentation and technical report.

## License and credits

The fitting approach was inspired by [SMPLify](https://smplify.is.tue.mpg.de/) and [SMPLify-X](https://github.com/vchoutas/smplify-x). This implementation uses its own solver and a separately installed [smplx](https://github.com/vchoutas/smplx) backend for MANO.

The original code and synthetic example in this repository use the [MIT License](LICENSE). External models, software and data retain their own licenses. No MANO files, captured datasets or learned weights are bundled. For research using MANO, cite Romero, Tzionas and Black, [Embodied Hands](https://mano.is.tue.mpg.de/), 2017.
