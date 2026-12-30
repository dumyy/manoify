# First annotation

[中文步骤](#中文步骤) · [Home](../README.md) · [Models](predictors.md) · [Workbench examples](visualizations/README.md)

Use a fresh CPython 3.11 environment. From the checkout, run `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS. An alternative on Windows is to run the executables in `.venv\Scripts` directly. If you only want to check the installation, use the [synthetic example](../README.md#start-here). It needs no model files.

## Fit landmarks

1. Download MANO from the [official site](https://mano.is.tue.mpg.de/) under the [applicable terms](../THIRD_PARTY_NOTICES.md). Keep the trusted `MANO_RIGHT.pkl` in a folder such as `./models`. Pickles and TorchScript files can execute code when loaded. Only register files you trust.
2. From the checkout, replace `./models` below with that folder. Quote paths containing spaces.

```bash
python -m pip install ".[workbench]"
python -m pip check
python -c "import torch, cv2, onnxruntime, av"
manoify models use mano ./models
manoify models check mano --side right
manoify-workbench --lang en --open
```

3. In **Import**, click **Load 2D example**, then **Fit**. Inspect the mesh, play the optimization and use **Export → JSON**. The file contains one frame with 45 local pose values, 10 shape coefficients, a rotation matrix, wrist translation, 21 joints and 778 vertices. Reimport the JSON to replay the annotation. An OBJ export contains just the current mesh in metres.
4. For left-hand photos, add `MANO_LEFT.pkl` to the same folder, run `manoify models check mano --side left` and restart.

## Fit an RGB photo

Stop the previous server. In the same environment, fetch [RTMPose Hand5](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose) from OpenMMLab and check a CPU forward pass.

```bash
manoify models install rtmpose
manoify models check mano rtmpose --side right
manoify-workbench --lang en --open
```

Choose **Import**, select a right-hand photo, draw a box around the entire hand, confirm **Right** and click **Fit**. If several models appear, select **RTMPose · 2D**. Supply the original camera intrinsics if known. With a single view the depth is ambiguous. Inspect reprojection and the side view before using the annotation. No hand detector is required for a manual box.

To use the [same photo as the README](visualizations/README.md), register your own FreiHAND evaluation archive. A fresh checkout has no dataset files. Multi-view and calibrated object examples require separate prepared inputs. [Video setup](workbench.md#视频姿态与拟合).

## Model paths and troubleshooting

- Both workbench launchers read your MANO directory. The separate batch fitting command still takes an explicit file, e.g. `manoify examples/hand3d.json --mano ./models/MANO_RIGHT.pkl --out runs/hand`. Without `--mano` the default skeleton example remains available.
- `manoify models list` shows saved paths and environment overrides. `use` stores an absolute path in `~/.manoify/paths.json`. Change `MANOIFY_HOME` to isolate settings and downloads. Use the same account and settings directory for configuration and launch. Restart the workbench after changes.
- Explicit environment variables such as `MANO_DIR` and `RTM_HAND` take priority. Source-relative legacy paths are fallback locations for the workbench. Register paths explicitly for identical results outside the checkout. `manoify models forget mano` removes the registration only.
- Offline setup with files already on disk: `manoify models use rtmpose ./rtm.zip` also accepts a trusted Hand5 ONNX file. The installer verifies the [pinned size and SHA-256](../manoify/model_cli.py) before saving downloaded artifacts. It does not verify the origin of user-supplied paths.
- For optional detection, install the `mediapipe` Python package, then run `manoify models install mediapipe` and `manoify models check mediapipe`. The detector helps select a crop. RTMPose still supplies the fit observations.
- For a [converted inference graph](predictors.md#prepare-a-network-once), use `manoify models use hamer ./hamer.torchscript` and `manoify models check hamer`. This checks loading, not inference parity. The same commands support WiLoR, AnyHand variants, Graphormer, MobRecon and A2J+ by key. Raw checkpoints require upstream export.
- The workbench listens on `127.0.0.1:8813` by default. Append `?lang=en` to use English controls, input diagnostics and MP4 review labels. File names and messages from external libraries retain their original text.
- Open **Examples** from the toolbar or import dialog. A hollow circle marks a shortcut that opens setup instructions. Your own videos need no gallery data. The drill and clamp use left-hand MANO. The cans, pudding box and palm photo use right-hand MANO.
- On Windows, a stalled or inaccessible pip cache can be bypassed with `python -m pip install --no-cache-dir ".[workbench]"`. If importing ONNX Runtime fails even after `pip check`, try standalone CPython 3.11 in a new environment. For missing commands, verify the active environment with `python -m pip show manoify`.

## 中文步骤

安装环境见[工作台说明](workbench.md#安装与启动)。在源码目录执行下面的命令。先从 [MANO 官网](https://mano.is.tue.mpg.de/)取得授权的 `MANO_RIGHT.pkl`，把 `./models` 换成该文件所在目录。路径含空格时加引号。仅登记和加载可信文件。

```bash
python -m pip install ".[workbench]"
manoify models use mano ./models
manoify models check mano --side right
manoify-workbench --open
```

在「导入」中点击「载入二维点示例」和「开始拟合」。检查三维表面，回放迭代，再点「导出 → JSON」。重新导入 JSON 可回放参数。OBJ 只含当前帧的网格，单位为米。

**使用照片**　先停止工作台，执行 `manoify models install rtmpose` 和 `manoify models check mano rtmpose --side right`，再启动工作台。选择一张右手照片，框住手腕及所有指尖，核对手别后开始拟合。手动画框无需安装检测器。使用左手时请另备 `MANO_LEFT.pkl`。复现首页照片见[示例库](visualizations/README.zh-CN.md)。

**已有文件**　`manoify models use rtmpose ./rtm.zip` 可登记本地压缩包或 ONNX 文件。`manoify models list` 查看登记状态。路径保存在 `~/.manoify/paths.json`，可通过 `MANOIFY_HOME` 隔离不同项目。环境变量优先，修改后重启。`forget` 只移除登记，保留文件。其他三维预测器需先[导出推理图](predictors.md#中文使用)。

**安装问题**　Windows 上 pip 缓存不可写或长期无响应时可加 `--no-cache-dir`。终端找不到命令时检查虚拟环境。`python workbench/server.py --open` 和安装后的启动命令共用已登记目录。

**批量拟合**　两个工作台入口都会读取登记的 MANO 目录。单独运行命令行拟合时仍需用 `--mano ./models/MANO_RIGHT.pkl` 指定文件，默认简化骨架示例不受登记影响。
