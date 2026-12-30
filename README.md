# Manoify — A Unified MANO Fitting and Hand Annotation Framework

[中文说明](README.zh-CN.md) · [Report (PDF)](docs/paper/Manoify.pdf) · [Visual guide](docs/visualizations/README.md) · [Architecture](ARCHITECTURE.md) · [Fitting](docs/fitting.md) · [Workbench](docs/workbench.md) · [Results](docs/benchmark.md) · [Changes](CHANGELOG.md)

Manoify turns hand observations into editable MANO annotations. Import keypoints or meshes, run a [predictor](docs/predictors.md) on an image or video, or replay existing MANO parameters directly.

![2D and 3D points, registered meshes and anchored surfaces enter fitting. Compatible MANO parameters also support direct replay.](docs/assets/manoify.png)

**From one frame to a sequence.** Fuse synchronized, calibrated MANO meshes or share hand shape across a track. For native video predictions, keep the original pose or refine it with soft 3D targets, temporal consistency and optional self-collision penalties.

[Explore the workbench](docs/visualizations/README.md) · [Read the methods and results](docs/paper/Manoify.md) · [References](docs/paper/references.bib)

## Start here

Use a fresh Python 3.11 environment and choose one route from the repository root. To fit a photo, go straight to the third row.

| Goal | Bring | Start |
| --- | --- | --- |
| Verify the install with a synthetic skeleton | Nothing | CPU example below |
| Turn landmarks into a mesh | Licensed right-hand MANO | [Load the 2D example](docs/start.md#fit-landmarks) |
| Annotate an RGB photo | MANO and a photo | [Set up RTMPose](#local-annotation-workbench) |

**Weight-free example**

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

![The workbench rotates a fitted hand, reveals its wireframe, compares the mesh with the FreiHAND photo and replays the fit](docs/assets/workbench-en.gif)

[Still image](docs/assets/workbench-en.png) · [Multi-view demo](docs/visualizations/README.md#synchronized-cameras-and-time) · [Grasp demo](docs/visualizations/README.md#hand-object-contact)

The **right palm** faces the camera, with the thumb on the right. The workbench runs RTMPose on the photo and fits MANO to 21 landmarks. Replay the fit, rotate the mesh to inspect the thumb, or export the annotation. [See the input and the DexYCB examples](docs/visualizations/README.md).

Place a trusted `MANO_RIGHT.pkl` from the [MANO project](https://mano.is.tue.mpg.de/) in `models/`. Left hands require `MANO_LEFT.pkl`. The install command below fetches RTMPose Hand5 from OpenMMLab and checks its digest. [First run and offline setup](docs/start.md).

```bash
python -m pip install ".[workbench]"
manoify models use mano ./models
manoify models install rtmpose
manoify models check mano rtmpose --side right
manoify-workbench --lang en --open
```

Choose **Import**, select a right-hand photo, box the wrist and fingertips and click **Fit**. Save an editable annotation with **Export → JSON**. To try the palm demo, [register your FreiHAND evaluation ZIP](docs/visualizations/README.md).

- **Video** — Track one hand. HaMeR and WiLoR, including AnyHand variants, supply wrist-relative poses. RTMPose supplies 2D landmarks for reprojection and estimated translation. Shared shape and temporal refinement are optional.
- **Compute** — The workbench prefers CUDA when available. Set `MANOIFY_DEVICE=cpu` before launch to force CPU execution. The inspector shows the device for each model stage.
- **Hand–object contact** — [Review contact predictions and anchors](docs/visualizations/README.md#hand-object-contact). Object-relative slip constraints require camera intrinsics, a distance field and synchronized object poses.

## Reading the results

From the source root, run `python -m benchmarks.report --out runs/report.json` to recompute the report tables from included scalar measurements. Rerunning inference requires separate [models and data](THIRD_PARTY_NOTICES.md).

On 3,960 FreiHAND images, fitting the same augmented Graphormer predictions directly moved vertices by **0.960 mm** on average. Fitting only their 21 joints moved vertices by **1.845 mm**. The corresponding aligned errors against the dataset reference were **5.972** and **6.009 mm**. These measure different properties. See [paired conversion](docs/benchmark.md#paired-conversion) for alignment and coverage, [evaluation](docs/evaluation.md) for scoring and [benchmark scripts](benchmarks/README.md) for reproduction.

## Contributors

- **dumyy** — Created Manoify in 2020 and leads the project’s design, research direction and evaluation.
- **OpenAI Codex** — AI coding assistant that helped implement fitting and visualization tools, run experiments and prepare the documentation and technical report.

## License and credits

The fitting approach was inspired by [SMPLify](https://smplify.is.tue.mpg.de/) and [SMPLify-X](https://github.com/vchoutas/smplify-x). This implementation uses its own solver and a separately installed [smplx](https://github.com/vchoutas/smplx) backend for MANO.

The original code and synthetic example in this repository use the [MIT License](LICENSE). External models, software and data retain their own licenses. [Workbench demos](docs/visualizations/README.md#image-credits) contain dataset imagery under separate terms. No MANO files, dataset archives or learned weights are bundled. For research using MANO, cite Romero, Tzionas and Black, [Embodied Hands](https://mano.is.tue.mpg.de/), 2017.

[Third-party notices](THIRD_PARTY_NOTICES.md) · [Cite this project](CITATION.cff) · [Contribute](CONTRIBUTING.md)
