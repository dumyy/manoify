# Single-image prediction and native conversion

[中文使用](#中文使用) · [Results](benchmark.md) · [Visual comparison](visualizations/README.md) · [Workbench](workbench.md)

Install `python -m pip install ".[predictors]"` from source, or choose `.[workbench]` for the local UI. Both extras support TorchScript and ONNX Runtime. Set `MANO_DIR` to the directory containing your licensed MANO files. Install the core library alone when handling existing observations without an image network.

| Predictor key | Local file variable | Consumed input | Output for fitting |
| --- | --- | --- | --- |
| `hamer` | `MANOIFY_HAMER` | 256×192 ViT input | Native MANO45, wrist-relative |
| `wilor` | `MANOIFY_WILOR` | 256×192 ViT input | Native MANO45, wrist-relative |
| `mobrecon` | `MANOIFY_MOBRECON` | 128×128 DenseStack DSConv | 778 vertices in metres |
| `graphormer` | `MANOIFY_GRAPHORMER` | 224×224 hand input | 778 wrist-relative vertices in metres |
| `a2j` | `MANOIFY_A2J` | 256×256 RGB, camera, right hand | 21 XYZ points in metres, estimated depth |
| `rtmpose` | `RTM_HAND` | 256×256 Hand5 ONNX or ZIP | 21 pixel observations with confidence and camera |

The first five rows use prepared `.torchscript` files. Set the variable to a local path or pass `weights=` to `load_predictor`. `WILOR_HAND` is a separate hand detector. No automatic download or upstream training package is required at inference time. Only use trusted models and respect the terms of each model and its assets. Exported graphs can embed MANO data.

## Model setup

[First run](start.md) covers an image from download through export with RTMPose. For a trusted converted graph, run `manoify models use hamer ./hamer.torchscript` followed by `manoify models check hamer`. Substitute the predictor key above. This checks loading and any embedded tag. Compare the actual forward pass with your upstream output before evaluating it. A raw training checkpoint still needs the upstream model and export step. The Python snippet below uses `MANO_DIR` explicitly.

## Predict and fit

```python
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import manoify

model = manoify.Mano(Path(os.environ["MANO_DIR"]) / "MANO_RIGHT.pkl", pose_dim=45)
rgb = np.asarray(Image.open("hand.jpg").convert("RGB"))
predict = manoify.load_predictor("hamer", model=model)
obs = predict(rgb)
result = manoify.fit(obs, model=model, mode="auto")
print(result["route"])
payload = manoify.export_mano45(model, result)
Path("hand.mano.json").write_text(json.dumps(payload), encoding="utf-8")
```

Use a single-hand RGB uint8 image. Pass `box=(x0,y0,x1,y1)` in original image pixels for a selected hand. The default uses the entire image. For RTMPose and A2J+ pass `camera=[fx,fy,cx,cy]` in that same frame. The single-image native API accepts right hands only. The [video workbench](workbench.md#视频姿态与拟合) also handles left hands by mirroring crops and converting rotations back to the tracked side. The mesh and 2D adapters mirror left inputs. The regression figures cover right hands. A wrist-relative result cannot recover absolute camera depth. Treat the input frame and calibration as separate metadata.

For existing native matrices use `manoify.native_mano45(prediction["pred_mano_params"], model=model)`. Supply local rotation matrices `[B,15,3,3]` including the pose mean, root rotations `[B,1,3,3]` or `[B,3,3]` and `betas [B,10]`. The target hand side must already match the matrices. Optional `wrist_m [B,3]` sets a known wrist position. A weak-perspective camera vector is unsuitable here. The resulting payload follows the direct replay route. Explicit `source="hamer"` or `"wilor"` calls still fit the vertices.

## Prepare a network once

Load the original network and checkpoint in its upstream environment first. Use an evaluation copy with inference dependencies installed and a compatible PyTorch version. Run the following from that environment with Manoify available. `network` is the loaded upstream object. Raw checkpoints alone do not encode all preprocessing or network definitions.

```python
from manoify.export_predictor import export_predictor

export_predictor("hamer", network, "models/hamer.torchscript")
```

- HaMeR needs `backbone` and `mano_head`. WiLoR needs `backbone`, `refine_net`, `mano` and `cfg.EXTRA.FOCAL_LENGTH`. Each export returns a tuple of local matrices, global matrices and betas. The weak-perspective camera head is discarded.
- MobRecon needs the DSConv model with its matching spirals and upsampling transforms. The exporter scales `mesh_pred` by 0.2. Keep graph indices on the same device as the network.
- Graphormer needs the hand model with attention outputs disabled. Pass `template=mesh_model`, `sampler=mesh_sampler` and `wrist_regressor=mano_joint_regressor[0]`. Replace custom sparse graph operators with traceable equivalents in the loader if needed. The tested local loader used dense adjacency. Check the export on real images against your own upstream forward pass. Upstream loaders and weights are external.
- CPU is the default runtime. The exporter validates one extra input after tracing. It cannot certify a new upstream revision. An export with fixed device literals may be CPU-only.
- For pre-cropped 224×224 FreiHAND right hands only, Graphormer accepts `predict(rgb, profile="freihand")` for single pass or `profile="freihand-tta"` for the 95-view protocol. These reproduce JPEG re-encoding and the frozen integer sampling grids. Generic photos use a single pass with no dataset-specific JPEG conversion.

## AnyHand RGB checkpoints

The [AnyHand RGB release](https://huggingface.co/chen-si-02/AnyHand-Models) supplies new weights for the existing `hamer` and `wilor` predictors. Select the checkpoint at export time. Keep each original export under its own filename. A raw training checkpoint cannot be passed to `load_predictor`.

1. Load the matching network, weights, MANO assets and configuration in the upstream environment. Check the image normalization, 256×192 ViT input, hand side and MANO mean. For HaMeR, verify the checkpoint configuration if its sidecar YAML is missing.
2. For WiLoR, use the [matching configuration](https://huggingface.co/chen-si-02/AnyHand-Models/blob/main/model_config_wilor.yaml). Its internal focal length is 1000. The checkpoint's training metadata records 500 and the original export uses 5000. This constant affects the refinement head during inference and is captured by tracing.
3. Export a fresh graph for each backend. Keep the graph local as it can include licensed model data. Check a real crop against the upstream forward pass before batch use.

```python
# Once in the upstream environment, with the configured WiLoR instance.
from manoify.export_predictor import export_predictor
export_predictor("wilor", network, "models/anyhand_wilor.torchscript")

# In Manoify, reuse the model and RGB array from the example above.
predict = manoify.load_predictor(
    "wilor", model=model, weights="models/anyhand_wilor.torchscript"
)
result = manoify.fit(predict(rgb), model=model, mode="auto")
payload = manoify.export_mano45(model, result)
```

For HaMeR use `"hamer"` in both calls and a separate `anyhand_hamer.torchscript`. The workbench accepts these files through the existing model variables. Both routes preserve the predicted MANO parameters through replay. For a controlled comparison keep detector boxes fixed within each backend. See the [paired evaluation](benchmark.md#anyhand-rgb-checkpoints).

## Independent 3D joints

The [A2J-Transformer+ implementation](https://github.com/ChanglongJiangGit/A2J-Transformer-Plus) uses a dataset-specific network. Use the **HO3D v2 RGB** checkpoint with the matching test model. The local check used revision `bbcc8da5041355ca60fb8b36ee7f0001f18b8086` and the upstream pure PyTorch deformable-attention implementation. The original loader may still need CUDA to construct anchors. Load the checkpoint strictly, switch to eval mode and make custom operators traceable before running `export_predictor("a2j", network, "models/a2j.torchscript")`. The exporter traces on CPU. Use the resulting file with the right-hand model and RGB array from the example above.

```python
predict = manoify.load_predictor("a2j", weights="models/a2j.torchscript", model=model)
# Example pinhole intrinsics for a 640 x 480 image. Replace with the actual calibration.
obs = predict(rgb, box=(160, 80, 450, 370), camera=[600, 600, 320, 240])
assert obs["joints_3d"].shape == (1, 21, 3)
result = manoify.fit(obs, model=model, mode="auto")
assert result["route"]["method"] == "joints3d"
```

Supply a tight xyxy box. The adapter expands the square by 1.25, warps float RGB to 256 pixels and divides by 255. It reorders the right-hand outputs to wrist first, maps UV back into the source image and converts differences in predicted depth to metres using 0.4 m per 256 units. It searches 0.1–2.0 m in 1 mm increments for the wrist depth that best matches five distances on a neutral MANO palm. Predicted XYZ uses camera axes (right, down, forward). This estimate can be biased by camera calibration, personal hand size and occlusion. The network supplies no mesh, per-joint visibility or measured absolute depth. The reference wrist used by the original evaluation protocol is never supplied here.

## Compare stages

Export one NPZ per stage with `manoify.evaluate.save_predictions`, identical sample IDs, metre coordinates and the same joint definition. Include wrist-first joints or `wrist_m` for wrist alignment. Use `--alignment none` to check a shared absolute coordinate frame.

```text
python -m manoify.benchmark --dataset example --split val --alignment wrist --reference gt.npz --original upstream.npz --prediction predictor.npz --converted mano.npz --refined refined.npz --out report.json
```

Omit unavailable stages. Supply predictions and at least one adjacent stage. Refinement needs a conversion baseline. Each transition reports valid paired counts, mean change, P95 absolute change, changes over 1 mm and geometric shift. PA uses proper rotations and its own valid ID intersection. Missing IDs, invalid predictions and collapsed PA rows are separate. Joint-only references support joint metrics only.

## 中文使用

使用 [AnyHand 权重](#anyhand-rgb-checkpoints)时，沿用 `hamer` 或 `wilor` 接口，按对应配置单独导出推理图。通过 `weights=` 指定文件或切换上表对应环境变量。WiLoR 配套焦距 1000 参与网络内部精修，导出时需要保留。原生参数默认直接回放。

从源码安装 `.[predictors]` 或 `.[workbench]`。按上表配置模型路径。五种三维模型需要先在上游环境加载网络，再通过 `export_predictor` 导出可信的本地推理文件。导出后统一环境可以运行各模型。原始权重、模型定义和训练依赖由用户另行取得，转换文件可能包含受限的 MANO 数据。

工作台导入照片后可在“单图预测”中选择已配置的模型。WiLoR 检测与三维重建分别配置。HaMeR 和 WiLoR 的单图接口只接右手，输出以腕为原点，直接回放。MobRecon 和 Graphormer 输出注册顶点，随后拟合 MANO。照片左侧显示原图，三维残差只衡量回放或拟合与输入几何的一致性。RTMPose 使用原图像素内参。[视频](workbench.md#视频姿态与拟合)可跟踪左手或右手，分别选择原生三维或 RTMPose 二维路径。

选择 `a2j` 可走[独立三维关节路径](#independent-3d-joints)。仅支持 HO3D v2 右手 RGB 权重。原图框会自动扩成 1.25 倍方框。Python 传入原图内参，工作台可以估算。网络给出像素位置和相对深度，用中性手掌的五段距离估计腕深，输出 21 个相机坐标系关节，单位米。深度仅供参考，单图 JSON 中标记为 `camera_estimated_depth`。不使用标注腕点或上游预测网格。

上面的 Python 示例可切换模型名称。已有原生旋转矩阵时直接使用 `native_mano45`。已有网格时仍可走旧的 `pred_vertices` 路径。需要评测时用 `manoify.benchmark` 将上游复现、参数化转换和可选精修分开，按相同 ID 统计精度、偏移和退化尾部。
