# Third-party materials

The [MIT license](LICENSE) covers the project's own code and original synthetic examples. External software, model files, datasets and images retain their own terms. A screenshot or a citation does not grant permission to redistribute its underlying data. This inventory identifies sources and usage. It does not establish ownership of third-party materials.

## Models and software

| Component | How Manoify uses it | Source and terms |
| --- | --- | --- |
| MANO | Licensed local parameters for fitting, replay and rendered hand geometry | [Project](https://mano.is.tue.mpg.de/) · [Terms](https://mano.is.tuebingen.mpg.de/license.html) |
| smplx | Optional Python backend installed by the MANO and workbench extras | [License](https://github.com/vchoutas/smplx/blob/main/LICENSE) |
| RTMPose Hand5 | Optional ONNX landmarks downloaded on request | [MMPose code, Apache 2.0](https://github.com/open-mmlab/mmpose/blob/main/LICENSE) · [Model information](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) |
| MediaPipe Hand Landmarker | Optional task file downloaded on request | [Code, Apache 2.0](https://github.com/google-ai-edge/mediapipe/blob/master/LICENSE) · [Model](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) |
| HaMeR | Local MANO predictions | [Code, MIT](https://github.com/geopavlakos/hamer/blob/main/LICENSE.md) |
| WiLoR | Local detection and MANO predictions | [Repository, CC BY-NC-ND 4.0](https://github.com/rolpotamias/WiLoR/blob/main/license.txt) |
| AnyHand | Alternative HaMeR and WiLoR checkpoints | [Code](https://github.com/chen-si-cs/AnyHand) · [Weights, CC BY-NC-ND 4.0](https://huggingface.co/chen-si-02/AnyHand-Models) |
| MobRecon | Mesh predictions | [HandMesh code, MIT](https://github.com/SeanChenxy/HandMesh/blob/master/LICENSE) |
| Mesh Graphormer | Mesh predictions | [Code, MIT](https://github.com/microsoft/MeshGraphormer/blob/main/LICENSE) |
| A2J-Transformer+ | Joint predictions | [Upstream patent notice and exclusion of commercial use](https://github.com/ChanglongJiangGit/A2J-Transformer-Plus) |
| TactoHand | Contact scores in prepared grasp examples | [Original contributions, MIT](https://huggingface.co/zhenqis123/TactoHand) · [DINOv3 backbone terms](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) |
| YCB objects | Calibrated surfaces in the grasp examples | [Requirements](docs/interaction-datasets.md) · [YCB](https://www.ycbbenchmarks.com/) |

The [download catalog](manoify/model_cli.py) records the specific URLs, sizes and checksums. Validate the terms for your use before downloading. Network exports can contain licensed geometry. Do not assume the upstream source code license applies to checkpoints or exports.

## Visual material and evaluation

- The `workbench*`, `rig*` and `grasp*` GIFs and PNGs in `docs/assets/` show the local UI with dataset imagery, crop previews, predicted landmarks, contact overlays or reconstructed surfaces. The GIFs use selected frames, pauses and interactive camera rotations. The sidebar can contain thumbnails from other examples. [FreiHAND](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html) by Zimmermann et al. (ICCV 2019) is provided for non-commercial research. [DexYCB](https://dex-ycb.github.io/) by Chao et al. (CVPR 2021) is distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See the [figure guide](docs/visualizations/README.md).
- The overview, architecture, video and contact diagrams and the [technical report](docs/paper/Manoify.md) include rendered geometry and derived research figures. The paired plots use FreiHAND predictions. The synchronized-camera plot uses DexYCB. Source datasets and upstream predictions are credited in the [bibliography](docs/paper/references.bib) and [benchmark notes](docs/benchmark.md).
- The report overview also shows A2J+ predictions on [HO3D](https://github.com/shreyashampali/ho3d) and a [HOT3D](https://www.projectaria.com/datasets/hot3d/license/) surface. For additional benchmarking, see [InterHand2.6M](https://mks0601.github.io/InterHand2.6M/). The repository does not supply dataset archives, MANO files or model weights.

## Distribution scope

The wheel contains the application and synthetic input examples. The source distribution also includes [numeric measurements](benchmarks/README.md), the paired error plot, methods, references and tests. Neither package includes the workbench recordings, screenshots, diagrams, the illustrated PDF, or the framework, qualitative and multiview figures. Permission to distribute all of their components together remains unconfirmed. A complete development checkout and its history may contain those illustrations.

## 中文说明

项目代码和自制示例采用 MIT 许可。上表分别列出各模型的代码、权重和使用入口。模型转换后仍需核对原条款，尤其是 WiLoR、AnyHand、A2J-Transformer+ 及 TactoHand 使用的 DINOv3 权重。安装包和源码发行包均不含模型权重、原始数据集、工作台动图、截图或含数据集图像和重建几何的报告插图。源码发行包保留评测统计、配对误差图、报告正文和参考文献。

Before redistributing graphics, verify the permissions for the underlying imagery, model-derived surfaces and objects for your intended use. The project does not offer these third-party materials under MIT.
