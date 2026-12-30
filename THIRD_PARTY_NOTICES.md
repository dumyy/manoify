# Third-party materials

The [MIT license](LICENSE) covers the project's own code and original synthetic examples. External software, model files, datasets and images retain their own terms. A screenshot or a citation does not grant permission to redistribute its underlying data. This inventory identifies sources and usage. It does not establish ownership of third-party materials.

## Models and software

| Component | How Manoify uses it | Source and terms |
| --- | --- | --- |
| MANO | Licensed local parameters for fitting, replay and rendered hand geometry | [Project](https://mano.is.tue.mpg.de/) · [Terms](https://mano.is.tuebingen.mpg.de/license.html) |
| smplx | Optional Python backend installed by the MANO and workbench extras | [License](https://github.com/vchoutas/smplx/blob/main/LICENSE) |
| RTMPose Hand5 | Optional ONNX landmark model fetched from OpenMMLab on explicit request | [Project and model information](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) |
| MediaPipe Hand Landmarker | Optional task file fetched from Google's model storage on explicit request | [Model and usage](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) |
| HaMeR, WiLoR, AnyHand, MobRecon, Mesh Graphormer, A2J-Transformer+ | External models and checkpoints, with local inference exports | [Adapters and sources](docs/predictors.md) · [References](docs/paper/references.bib) |
| TactoHand, YCB objects | Optional contact predictions, calibrated geometry and object poses | [Requirements](docs/interaction-datasets.md) · [YCB](https://www.ycbbenchmarks.com/) |

The [download catalog](manoify/model_cli.py) records the specific URLs, sizes and checksums. Validate the terms for your use before downloading. Network exports can contain licensed geometry. Do not assume the upstream source code license applies to checkpoints or exports.

## Visual material and evaluation

- `docs/assets/workbench*.png`, `rig.png` and `grasp.png` show the local UI with dataset imagery, crop previews, predicted landmarks, contact overlays or reconstructed surfaces. The sidebar can contain thumbnails from other examples. [FreiHAND](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) by Zimmermann et al. (ICCV 2019) is provided for non-commercial research. [DexYCB](https://dex-ycb.github.io/) by Chao et al. (CVPR 2021) is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [figure guide](docs/visualizations/README.md).
- The overview, architecture, video and contact diagrams and the [technical report](docs/paper/Manoify.md) include rendered geometry and derived research figures. The paired plots use FreiHAND predictions. The synchronized-camera plot uses DexYCB. Source datasets and upstream predictions are credited in the [bibliography](docs/paper/references.bib) and [benchmark notes](docs/benchmark.md).
- For additional benchmark data, consult [HO3D](https://github.com/shreyashampali/ho3d#terms-of-use), [HOT3D](https://facebookresearch.github.io/hot3d/), [InterHand2.6M](https://mks0601.github.io/InterHand2.6M/) and their providers before reuse. The repository does not supply dataset archives, MANO files or model weights.

Before redistributing graphics, verify the permissions for the underlying imagery, model-derived surfaces and objects for your intended use. The project does not offer these third-party materials under MIT.
