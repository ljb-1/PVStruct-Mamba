# PVStruct-Mamba for Rooftop Photovoltaic Panel Segmentation

[Paper DOI](https://doi.org/10.1016/j.apenergy.2026.129641) · [How the code maps to the paper](docs/implementation.md)

This repository contains the complete PVStruct-Mamba network from the paper's experimental codebase. You can build the model directly in PyTorch or use the MMSegmentation plugin for training and testing. Both interfaces share the same layers and preserve the original parameter names.

## Getting started

| Task | Files |
| --- | --- |
| Check the inputs and outputs of the complete model | [model.py](pvstruct_mamba/model.py) |
| Explore the four-stage encoder, horizontal and vertical convolutions, and adaptive fusion | [encoder.py](pvstruct_mamba/encoder.py) |
| Inspect the global state-space branch and four-directional scan | [ss2d.py](pvstruct_mamba/ss2d.py) · [scan.py](pvstruct_mamba/scan.py) |
| Explore SGF, SF, DAP, and the segmentation head | [decoder.py](pvstruct_mamba/decoder.py) |
| Integrate the model with MMSegmentation | [mmseg_plugin.py](pvstruct_mamba/mmseg_plugin.py) · [Shared configuration](configs/_base_/common.py) |

Run this example from the repository root to check the model's input and output shapes. The example uses randomly initialized weights. Meaningful segmentation results require trained weights.

```python
import torch
from pvstruct_mamba import PVStructMamba

model = PVStructMamba().eval()
with torch.inference_mode():
    x = torch.randn(1, 3, 256, 256)
    logits = model(x)
    mask = logits.argmax(dim=1)
print(logits.shape)  # [1, 2, 256, 256]
print(mask.shape)    # [1, 256, 256]
```

The model takes normalized RGB tensors as input. The inference script applies the mean and standard deviation used in the original experiments and writes a single-channel PNG mask. Background pixels have value `0` and photovoltaic (PV) panel pixels have value `1`. The mask looks almost black in most image viewers. To see the panel outlines, multiply a copy of the mask by 255.

## Configurations and weights

The model described in the paper has four encoder stages with depths `(2, 2, 4, 2)` and channel counts `(32, 64, 128, 256)`. The directional convolutions use `1×5` and `5×1` kernels. The decoder applies semantic-guided fusion (SGF), selective fusion (SF), and detail-adaptive participation (DAP) in sequence. It then upsamples the two-channel output to the input resolution.

| Configuration | Default seed | Input size | Training iterations |
| --- | ---: | ---: | ---: |
| [PV01](configs/pv01.py) | 3 | 256×256 | 9,700 |
| [H-RPVS](configs/hrpvs.py) | 2 | 256×256 | 88,000 |
| [PV03](configs/pv03.py) | 0 | 512×512 | 138,000 |

## Environment and data

Standalone inference requires PyTorch, NumPy, and Pillow. For training, testing, and evaluation, follow the [installation instructions](#installation). For full-scale GPU training, we recommend compiling VMamba's oflex extension. The PyTorch reference implementation works without the extension, but larger inputs substantially increase training time and GPU memory use.

For each dataset, place the images in `img_dir/train`, `img_dir/val`, and `img_dir/test` and the corresponding masks in `ann_dir/train`, `ann_dir/val`, and `ann_dir/test`. By default, each RGB image and its single-channel mask must have the same filename and use the `.tif` extension.

Training masks must use `0` for background and `1` for PV panels. Training ignores pixels labeled `255`. If your masks use `255` for PV panels, convert those pixels to `1` before training.

This repository does not include the training data, the original split lists, or the trained weights used in the paper. Table 2 of the paper reports the following sample counts.

| Dataset | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| PV01 | 385 | 127 | 133 |
| H-RPVS | 3,519 | 1,173 | 1,174 |
| PV03 | 5,536 | 1,844 | 1,852 |

The counts alone are insufficient to reconstruct the original splits.

## Training, weight export, and testing

### Training and testing on H-RPVS

```bash
python -m tools.run train configs/hrpvs.py
```

After training, use `--checkpoint` to specify your local weights. Replace the example path with the path to your checkpoint.

```bash
python -m tools.run test configs/hrpvs.py --checkpoint path/to/your_model.pth
```

If the checkpoint contains MMEngine training metadata and you trust its source, add `--trust-checkpoint`. The default output directory for predicted masks is `predictions/hrpvs/seed2`. For subsequent runs, use `--pred-dir` to specify an empty directory.

### Training on PV01 and PV03

Both configurations use AdamW with an initial learning rate of 0.0006, weight decay of 0.01, and a batch size of 4. Cross-entropy loss and Dice loss each have a weight of 1. The training loop saves the checkpoint with the highest validation mIoU.

```bash
python -m tools.run train configs/pv01.py --data-root data/PV01
python -m tools.run train configs/pv03.py --data-root data/PV03_512
```

After training, replace `best_mIoU_iter_N.pth` below with the filename of your best checkpoint. Use `--trust-checkpoint` only for full checkpoints you created yourself or obtained from a trusted source. This option allows the exporter to deserialize training metadata. The exported file contains only the model tensors.

```bash
python -m tools.export_weights work_dirs/pv01/seed3/best_mIoU_iter_N.pth checkpoints/pv01.pth --trust-checkpoint
python -m tools.run test configs/pv01.py --checkpoint checkpoints/pv01.pth --pred-dir predictions/pv01
python -m tools.evaluate_masks --dataset pv01 --pred predictions/pv01 --gt data/PV01/ann_dir/test
```

To run inference on a single image or a directory of images, use the command below. Provide pre-cropped image tiles and keep the output directory separate from the input directory. The script preserves each tile's pixel dimensions. The output PNGs do not retain the original georeferencing.

```bash
python -m tools.infer --checkpoint checkpoints/pv01.pth --input data/PV01/img_dir/test --output predictions/demo
```

## Installation

For training, start with a fresh Python 3.10 environment. The mask evaluator also requires OpenCV. The following commands target Linux with CUDA 11.8 and PyTorch 2.1.1.

```bash
python -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install mmcv==2.1.0 --only-binary=mmcv -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
python -m pip install -r requirements.txt
```

For CPU checks, replace `cu118` with `cpu` in both wheel URLs. Use the full `mmcv` package with its compiled operators.

For GPU training, the model uses VMamba's `selective_scan_cuda_oflex` when available. It also supports the original `selective_scan_cuda` interface. If neither extension is available, the model falls back to the differentiable PyTorch reference implementation.

To build oflex on a CUDA development machine with a compatible CUDA toolkit, compiler and visible GPU, run the following from outside this repository.

```bash
git clone https://github.com/MzeroMiko/VMamba.git
python -m pip install ninja einops packaging wheel
python -m pip install --no-build-isolation ./VMamba/kernels/selective_scan
python -c "import torch, selective_scan_cuda_oflex"
```
