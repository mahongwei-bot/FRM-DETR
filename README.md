# FRM-DETR | Ship detection in foggy conditions

The [reproduction directory](reproduction) contains the [detector configuration](reproduction/models/FRM-DETR.yaml), [custom layers](reproduction/ultralytics/nn/extra_modules), a bundled Ultralytics runtime and command-line tools. The original standalone module demo is retained separately at the repository root.

## Checkpoint requests

To request trained weights, contact the corresponding author, Chang Lin, via the correspondence address in the paper. Specify the model, dataset (original iShip-1, synthetic-fog iShip-1 or IWSD), table or figure and, if applicable, seed. Ask for the checkpoint hash, class order and run configuration with the file. No trained checkpoints or dataset images are distributed in this repository. Only load trusted PyTorch checkpoints. An earlier MALA checkpoint is incompatible with claims about FogMALA.

## Setup

Use a fresh environment (Python 3.12 recommended). Run all following commands from `reproduction/`. Install a matching [PyTorch and torchvision pair](https://pytorch.org/get-started/previous-versions/) for your CPU or GPU first. The paper environment used PyTorch 2.9.1 and CUDA 13.0. The bundled runtime is imported directly.

```bash
cd reproduction
python -m pip install -r requirements.txt
python run.py check --device cpu
```

The check builds the unfused training architecture with the YAML class count. Training reads the actual class count from the dataset. The deployed parameter count is reported by the benchmark after fusion.

## Data and fog synthesis

Obtain the original images and YOLO labels from the dataset providers. Keep the original splits. Copy [data.example.yaml](reproduction/data.example.yaml) to the dataset root as data.yaml, set an absolute `path` there and check class order. Each split has sibling images/ and labels/ directories. For IWSD use its own classes and validation split.

For synthetic fog, first export one **metric** depth map per image using [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth) outdoor Virtual KITTI 2 weights (maximum depth 80 m). Save the 2-D depth array as stem.npy or stem_raw_depth_meter.npy. Use a separate empty destination for each split. Copy the matching labels unchanged.

```bash
python fog_synthesis.py --images clear/train/images --depth depth/train --output fog/train/images --seed 0
python fog_synthesis.py --images clear/val/images --depth depth/val --output fog/val/images --seed 1
python fog_synthesis.py --images clear/test/images --depth depth/test --output fog/test/images --seed 2
```

[The script](reproduction/fog_synthesis.py) samples beta from 0.01, 0.015, 0.02, 0.025 and 0.03, applies vertical modulation, low-frequency noise and smoothing, and records each assignment in images_beta.csv beside the output directory. Use e.g. `--beta 0.03` for fixed strength. Seeds above illustrate a repeatable new generation. Exact historical pixels require the original inputs, depth arrays and random state.

## Train, evaluate and predict

[run.py](reproduction/run.py) supports fresh training, optional initialization with --weights, validation and prediction. Replace example paths with actual paths. Use --device cpu for CPU checks. Give each seed its own run name.

```bash
python run.py train --data fog/data.yaml --epochs 100 --batch 8 --imgsz 640 --seed 0 --device 0 --name frm_s0
python run.py check --weights runs/frm_s0/weights/best.pt --device cpu
python run.py val --weights runs/frm_s0/weights/best.pt --data fog/data.yaml --split test --imgsz 640 --device 0
python run.py predict --weights runs/frm_s0/weights/best.pt --source fog/test/images --conf 0.2 --device 0
```

Verify the encoder is TransformerEncoderLayer_FogMALA. Use the same checkpoint for quantitative and qualitative evaluation of a given run.

## Forward-pass FPS

```bash
python benchmark.py --weights runs/frm_s0/weights/best.pt --device 0 --imgsz 640 --warmup 200 --iterations 1000
```

[benchmark.py](reproduction/benchmark.py) uses evaluation mode, deployment conversion and fusion, a preloaded random FP32 tensor of shape 1 × 3 × 640 × 640 and CUDA synchronization before and after each timed forward pass. FPS equals iterations divided by total timed seconds. External processing and transfer are excluded. A raw index-wise comparison is diagnostic only because decoder queries may reorder.

## Full-frame Grad-CAM++

```bash
python heatmap.py --weights runs/frm_s0/weights/best.pt --image fog/test/images/example.jpg --layer 20 --conf 0.2 --output cam.png --device 0
```

[heatmap.py](reproduction/heatmap.py) is a reconstructed FRM-DETR visualization utility. The historical plotting script is unavailable. This example does not establish the original Fig. 8 settings or reproduce its scores. The script uses an unfused FP32 model in evaluation mode, square RGB resize, division by 255, and the sum of the highest class probabilities for queries above threshold (up to --topk). Layer 20 is the P3 fusion output. Heatmaps are normalized over the entire image. Boxes and gradients come from one forward pass. The PNG is accompanied by JSON with checkpoint and image SHA-256 hashes, arguments, class IDs, raw scores and normalized center-format boxes. Review local paths before sharing JSON. Other detectors require their own adapters.

## Original module demo

The root demo checks individual modules in a separate environment with a compatible installed Ultralytics package.

```bash
python -m pip install -r requirements.txt
python frm_detr.py
```

- [modules/block.py](modules/block.py) implements the C2f-RMBC block.
- [modules/gcconv.py](modules/gcconv.py) implements GCConv.
- [modules/PlainUSR.py](modules/PlainUSR.py) provides RepMBConv.
- [modules/transformer.py](modules/transformer.py) implements the FogMALA encoder layer.

The C2f-RMBC and GCConv modules import their base layers from the installed Ultralytics package.

## Attribution

Parts of the FRM-DETR source were adapted from Ultralytics v8.0.201 under the GNU Affero General Public License v3.0. [Ultralytics v8.0.201](https://github.com/ultralytics/ultralytics/tree/v8.0.201) · [License](LICENSE)

RepMBConv is based on PlainUSR, and GCConv is based on Golden Cudgel Network. FogMALA builds on the Magnitude-Aware Linear Attention segmentation implementation. The upstream MIT and Apache 2.0 notices are included. [PlainUSR](https://github.com/icandle/PlainUSR) · [Golden Cudgel Network](https://github.com/gyyang23/GCNet) · [MALA implementation](https://github.com/qhfan/MALA/blob/main/segmentation/mmseg/models/backbones/MALA.py) · [Upstream notices](licenses)
