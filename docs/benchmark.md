# Single-frame benchmark

[Project home](../README.md) · [Technical report](paper/Manoify.pdf) · [Workbench examples](visualizations/README.md) · [Evaluation protocol](evaluation.md)

## AnyHand RGB checkpoints

Run `python -m benchmarks.report --out runs/report.json` from the checkout to recompute this comparison and the report tables. The [measurement guide](../benchmarks/README.md#recompute-the-report) describes coverage, units and the additional inputs needed to score predictions again.

We reran the original and [AnyHand](https://github.com/chen-si-cs/AnyHand) RGB checkpoints on the same 3,960 FreiHAND evaluation images. We held the input tensors fixed within each pair. HaMeR used full 224-pixel square crops. WiLoR reused 3,959 detections and one full-image fallback. PA-J and PA-V are separately aligned joint and vertex errors in mm. F-scores use aligned surfaces. The paper column quotes [AnyHand, Table 2](https://arxiv.org/pdf/2603.25726#page=7).

| Upstream | PA-J | PA-V | F@5 | F@15 | PA-V after replay | Paper PA-V |
|---|---:|---:|---:|---:|---:|---:|
| HaMeR | 6.0460 | 5.7069 | .7850 | .9902 | 5.7069 | 5.7 |
| HaMeR + AnyHand | 5.8713 | 5.5316 | .7956 | .9909 | 5.5316 | 5.246 |
| WiLoR | 5.5073 | 5.1080 | .8244 | .9926 | 5.1080 | 5.1 |
| WiLoR + AnyHand | 5.4497 | 5.1013 | .8242 | .9934 | 5.1013 | 5.046 |

HaMeR improved on 2,217 images (56.0%) with a mean PA-V change of −0.1753 mm. WiLoR improved on 1,894 (47.8%). Its mean changed by −0.0068 mm while its median paired change was +0.0407 mm. The WiLoR headline uses the released inference YAML (focal length 1000). Holding the AnyHand weights fixed and using 500 or 5000 changed mean PA-V by less than 0.0001 mm. The local AnyHand results remain 0.286 and 0.055 mm above the paper. We could not verify matching per-image crops or evaluation predictions.

The full run used the upstream FP32 networks with the transformer blocks executed in groups to limit device memory. All native predictions went through MANO45 conversion, JSON export and replay with no iterative refinement. Each AnyHand backend had mean wrist-relative vertex displacement below 0.00002 mm. In a separate 48-image check per backend, the [standalone inference exports](predictors.md#anyhand-rgb-checkpoints) and replay together differed from the batched GPU outputs by 0.00003 mm for HaMeR and 0.00047 mm for WiLoR on average. The accuracy difference between checkpoints already appears upstream. This is a local comparison on a previously inspected evaluation split.

## Independent 3D joint predictor

[A2J-Transformer+](https://github.com/ChanglongJiangGit/A2J-Transformer-Plus) uses HO3D v2 RGB weights. We replayed 64 training images (16 sequences, four frames each) with frozen detection boxes, original camera intrinsics and geometric wrist depth. MediaPipe supplied boxes only. Neither the reference wrist nor a predicted surface was used to generate the observations. The CPU graph and the previous upstream GPU pipeline differed by 0.034 mm on average after wrist alignment. The maximum absolute normalized input difference was 0.0000185.

| Inputs | n | Wrist MPJPE before → after | ST-MJE before → after |
| --- | ---: | ---: | ---: |
| All | 64 | 14.30 → 14.84 | 14.13 → 14.76 |
| Detector hit | 51 | 6.56 → 7.72 | 5.52 → 6.86 |
| Full-frame fallback | 13 | 44.62 → 42.77 | 47.94 → 45.76 |

Units are mm. The default joint route uses 45 pose coordinates and 15 LM steps. We regressed the output mesh to HO3D joints (tips 744, 333, 444, 555, 672). ST matches the wrist-to-middle-MCP length and translates the wrist. All 64 annotations replayed within 0.001 mm. Conversion increased average joint error. The earlier 30-component, 30-step configuration with a dataset regressor and prior weight 10 gave 13.74 mm ST-MJE with these same inputs. These development checks cannot establish test-set accuracy or reproduce a protocol that supplies wrist depth.

## Predictor integration

These checks compare the new local inference graphs against frozen upstream predictions on the same 48 evenly spaced FreiHAND images. Each stage uses proper-rotation PA-MPVPE in mm. Shift measures wrist-aligned mean vertex distance between the new and frozen upstream outputs, before conversion. The 3,960-image historical paper comparison below uses its own alignment and inputs.

| Model | Frozen | New predictor | Converted | Mean shift |
| --- | ---: | ---: | ---: | ---: |
| HaMeR | 5.520883 | 5.520883 | 5.520883 | 0.000026 |
| WiLoR | 5.088139 | 5.088193 | 5.088193 | 0.003594 |
| MobRecon DSConv | 6.980667 | 6.980909 | 6.760109 | 0.019203 |
| Graphormer single pass | 5.851983 | 5.851883 | 5.777269 | 0.012782 |

All four paths returned 48 results. Each exported MANO45 replay reproduced the converted vertices exactly in the same CPU environment. HaMeR used full square crops, WiLoR reused the frozen detector boxes, and Graphormer used the explicit FreiHAND JPEG and crop profile. One additional Graphormer image matched all 95 archived input tensors and had 0.018 mm mean vertex shift after fusion. This sample does not establish equivalence across all images.

On all 3,960 **cached** WiLoR predictions, direct native conversion moved vertices by 0.000018 mm on average after wrist alignment. Adding the earlier independent 2D refinement increased mean PA-V by 0.00357 mm. The absolute change had a 95th percentile of 0.603 mm and 23 samples worsened by more than 1 mm. This experiment reused stored parameters and refinement outputs. [Run a staged evaluation](predictors.md#compare-stages).

The goal is to recover reusable MANO parameters while measuring two different costs. **Input shift** measures how much the conversion moves a predicted mesh. **Reference error** measures how close the result is to independent dataset annotations. A fit can improve one and worsen the other.

All results below are local evaluations. No leaderboard submissions were made. Zero-shot here means that the fitter uses no target-specific learned mapping or person-specific calibration. Upstream models may have trained on the corresponding training splits. These partitions have been inspected during development. The results are descriptive and do not constitute a fresh blind test.

## Historical FreiHAND evaluation, 3,960 images

The first table uses each upstream method's native joint output. PA-J and PA-V are mean joint and vertex errors after separate similarity alignment, in mm. F-scores use aligned surface distances at 5 and 15 mm.

| Method | PA-J | PA-V | F@5 | F@15 |
|---|---:|---:|---:|---:|
| [HaMeR](https://arxiv.org/pdf/2312.05251), author boxes | 6.046 | 5.707 | .785 | .990 |
| [MobRecon](https://arxiv.org/pdf/2112.02753), DenseStack | 6.849 | 7.182 | .695 | .979 |
| [WiLoR](https://arxiv.org/html/2409.12259v2), author detector | 5.507 | 5.108 | .8244 | .9926 |
| [Mesh Graphormer](https://arxiv.org/pdf/2104.00272), single pass | 6.321 | 6.471 | .7385 | .9829 |
| Mesh Graphormer, test-time augmentation | 5.882 | 6.037 | .7639 | .9861 |

The [WiLoR evaluation script](https://gist.github.com/rolpotamias/17cf7c5cba0bd5f3d970758217d37c6c) uses YOLO with a 0.2 cutoff. One missed detection used the full image. F@5 was 0.0006 below the published .825 in both single-image and batched runs. Mesh Graphormer used the [METRO TSV example](https://github.com/microsoft/MeshTransformer/blob/main/metro/tools/tsv_demo_freihand.py) to reconstruct JPEG re-encoding, center (112,112) and scale 0.9. The [fusion script](https://github.com/microsoft/MeshGraphormer/blob/main/src/tools/run_hand_multiscale.py) adds 95 aligned predictions to the default prediction. All four metrics match the paper at its printed precision. The original TSV and submission archives were unavailable for byte comparison.

### Paired conversion

[Figure 2](paper/qualitative.png) shows per-vertex displacement. [Figure 3](paper/paired.png) compares that displacement with the change in aligned reference error. The [workbench guide](visualizations/README.md) separates these figures from the interactive examples in the local application.

Each block uses the same upstream meshes throughout. All joint metrics here use a common vertex regressor with tips 744, 320, 443, 555 and 672. J, V and shift use wrist alignment only. All values are in mm.

| Upstream and conversion | J | PA-J | V | PA-V | Input shift |
|---|---:|---:|---:|---:|---:|
| WiLoR, native MANO | 10.555 | 4.900 | 10.427 | 5.108 | 0 |
| Same parameters refined with independent 2D | 10.676 | 4.909 | 10.543 | 5.112 | 2.348 |
| Mesh Graphormer, augmented | 13.341 | 5.832 | 13.115 | 6.037 | 0 |
| Regress 21 joints and fit | 13.170 | 5.817 | 12.966 | 6.009 | 1.845 |
| Fit 778 vertices directly | 13.281 | 5.817 | 13.040 | 5.972 | 0.960 |

Preserve native MANO when available. For registered meshes, direct fitting preserved the input better on average. The historical FreiHAND PA columns above allow reflections. One direct fit increased PA-V by more than 1 mm under that convention. The [technical report](paper/Manoify.md) uses proper rotations for the paired experiment.

Recomputing over the same 3,960 Mesh Graphormer predictions gives the following PA-MPVPE in mm. Two upstream surfaces changed under the reflection rule. The threshold counts are per image, relative to the upstream prediction.

| Similarity alignment | Upstream | Mesh fit | Joint fit | Mesh fit worse by >1 mm |
| --- | ---: | ---: | ---: | ---: |
| Orthogonal, reflections allowed | 6.037039 | 5.972347 | 6.009228 | 1 |
| Proper rotation only | 6.037489 | 5.972347 | 6.009228 | 0 |

See [the evaluation guide](evaluation.md) for scoring your own predictions. This table uses historical prediction caches. The repository includes the protocol and aggregate values, without the frozen predictions.

For joint-only inputs the 21-point path generates a complete mesh, with shape and twist remaining ambiguous.

## Coverage and additional observations

An earlier frozen experiment covered 17 configurations. FreiHAND used six, including WiLoR with HaMeR boxes and single-pass Graphormer. HO3D v3 used eight with official boxes, HO3D v2 used two, and DexYCB S1 used one. These are representative paths. HO3D v2 and v3 overlap and should be reported separately.

| Split and input | Samples | Wrist J before → after independent 2D | PA-V before → after |
|---|---:|---:|---:|
| HO3D v3, A2J+ geometric depth converted to MANO | 20,137 | 23.525 → 21.542 | 9.937 → 9.589 |
| HO3D v3, HaMeR | 20,137 | 14.549 → 14.010 | 6.921 → 6.751 |
| HO3D v2, A2J+ geometric depth converted to MANO | 11,524 | 23.460 → 21.799 | 10.087 → 9.857 |
| DexYCB S1, HaMeR | 104,128 | 26.950 → 26.349 | unavailable |

Independent 2D used a separate UA-Fit HRNet teacher, per-joint precision, a fixed shape and a pose prior around the starting prediction. These are research runs with external models. The package does not bundle those networks. DexYCB includes 35,748 full-image fallbacks. Absolute camera-space J remained 118.883 mm after refinement. No mesh reference was used there.

With the same 11,524 HO3D v2 A2J+ geometric-depth joint predictions, PA-V was 10.087 for Manoify, 9.892 for parafit, 10.008 for ContactPose and 11.076 for Minimal-IK. These are local adaptations with different budgets. On FreiHAND HaMeR, a separate kinematics and contact pass reduced the proportion of meshes with detected cross-region triangle intersections from 28.81% to 4.80%, with PA-V changing from 5.707 to 5.706 mm. This check covers selected region pairs and cannot certify physical validity.

## Frozen settings for 0.8.0.dev0

| Route | Default | Paired conversion above |
|---|---|---|
| 2D with calibrated camera | Adam, 180 steps | Independent refinement is a separate experiment |
| 3D joints | Adam, 180 steps, prior weight 1 | 30 PCA coefficients, LM, 30 steps, prior weight 10 |
| Registered mesh | LM, 20 steps, no pose step cap or shape bound | 45 pose coordinates, 20 steps |
| Anchored surface | 100 steps | Outside this comparison |

Initialization study on the earlier FreiHAND and HO3D v3 inputs used the same 15-step LM budget, free shape and a mean-centered prior for each start. On FreiHAND with a 3D target, using the upstream parameters reduced PA-V by 0.181–0.207 mm relative to palm alignment. On HO3D v3 the difference was about 0.001 mm. A small synthetic 2D-to-3D lifter with eight extra IK steps did worse in all four 3D groups. It is excluded from the distribution.

For existing annotations, principal-axis export removed extreme local rotation representations on 646 of 40,274 HO3D v3 mesh outputs, with a maximum observed vertex shift below 0.001 mm. Optional 0.5 radian pose steps apply to registered mesh fitting. Neither option validates anatomy. See the [usage guide](../README.md) and [evaluation protocol](evaluation.md) for commands and input conventions.
