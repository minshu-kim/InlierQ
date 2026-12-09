# 2D Object Detection

This repository contains the W4A16 and W4A4 calibration and COCO validation examples for Faster R-CNN with ResNet-50 and RetinaNet with RegNet-3.2GF. We benchmarked all three deployments on an NVIDIA GeForce RTX 4090 D.

| Deployment | Weights and compute | CUDA Graph scope |
| --- | --- | --- |
| FP16 | Original detector with MMCV FP16 inference | Eager |
| W4A16 | Packed per-group affine INT4 weights, transient decode for FP16 convolution | Eager |
| W4A4 | Packed INT4 weights, fused A4 conversion and INT4 Tensor Core MMA | Backbone and FPN |

The fused W4A4 deployment uses calibrated weights, folded smoothing, original FP16 rounding, W4A16 downsampling exceptions and FP16 endpoints. Detection heads and NMS remain eager in all three rows.

## Detection accuracy on COCO val2017

These results use the same quantized checkpoints as the efficiency benchmarks [below](#inference-efficiency-on-rtx-4090-d) (calibration seed 1005). AP is averaged over IoU thresholds from 0.50 to 0.95 in steps of 0.05. AP50 and AP75 use IoU thresholds of 0.50 and 0.75, respectively. All scores are on a 0-100 scale.

| Detector | Precision | AP | AP50 | AP75 |
| --- | --- | ---: | ---: | ---: |
| Faster R-CNN (ResNet-50) | FP32 | 37.9 | 58.1 | 41.2 |
| Faster R-CNN (ResNet-50) | W4A16 | 36.5 | 57.0 | 39.3 |
| Faster R-CNN (ResNet-50) | W4A4 | 35.2 | 55.5 | 38.0 |
| RetinaNet (RegNet-3.2GF) | FP32 | 39.0 | 58.4 | 41.9 |
| RetinaNet (RegNet-3.2GF) | W4A16 | 38.3 | 57.2 | 40.9 |
| RetinaNet (RegNet-3.2GF) | W4A4 | 35.9 | 53.9 | 38.6 |

## Inference efficiency on RTX 4090 D

Both detectors were evaluated on COCO val2017 at batch size 1. Speedup is the FP16 eager mean latency divided by the deployment's mean latency. The W4A4 measurements include CUDA Graph replay for the backbone and FPN. Model and peak savings are relative to the same detector's FP16 model storage and peak allocated GPU memory, respectively.

### **Faster R-CNN with ResNet-50**

| Deployment | Model MiB | Model saving | Peak MiB | Peak saving | Mean ms | P95 ms | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 159.2 | 0.0% | 426.5 | 0.0% | 49.2 | 215.0 | 1.00x |
| w4a16 | 82.6 | 48.1% | 366.9 | 14.0% | 60.1 | 224.9 | 0.82x |
| w4a4 | 88.8 | 44.2% | 384.7 | 9.8% | 28.8 | 84.2 | 1.71x |

### **RetinaNet with RegNet-3.2GF**

| Deployment | Model MiB | Model saving | Peak MiB | Peak saving | Mean ms | P95 ms | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 98.5 | 0.0% | 336.7 | 0.0% | 52.8 | 219.7 | 1.00x |
| w4a16 | 43.5 | 55.8% | 281.7 | 16.3% | 63.7 | 226.2 | 0.83x |
| w4a4 | 45.7 | 53.6% | 306.7 | 8.9% | 30.7 | 98.1 | 1.72x |

## Setup

Use Linux, an SM89 GPU, and a CUDA toolkit with nvcc 11.8 or newer. The setup script creates or uses the Conda environment named inlierq.

```bash
bash Detector2D/setup.sh
conda activate inlierq
bash scripts/build_native.sh
```

The build fetches the NVIDIA CUTLASS v3.2.1 headers if needed. To use an existing checkout, set CUTLASS_INCLUDE_DIR to its include directory. Native binaries are generated locally.

## Calibration and validation

Run the two original recipes from the repository root. Both default to Faster R-CNN, GPU 0, 64 COCO training images and seed 1005. Pass `retinanet` as the first argument for RetinaNet with RegNet-3.2GF. Use `COCO_ROOT` for a different COCO location and `OUTPUT_DIR` for a fresh result directory.

```bash
GPU=0 bash scripts/calib_det2d_w4a16.sh faster_rcnn
GPU=0 bash scripts/calib_det2d_w4a4.sh faster_rcnn
```

- **W4A16** uses per-group affine W4 with group size 64 and FP16 activations. The top 5% inlier sites supply AWQ statistics and reconstruction errors for 20 scale candidates and 10 clipping candidates. Calibration writes `quantized.pt`; full reference-backend COCO validation writes `w4a16_metrics.json`.
- **W4A4** uses per-channel symmetric W4 and per-tensor affine A4 with the mixed-precision exceptions described below in the W4A4 guide. A two-component GMM selects sites at posterior probability 0.9 or higher. After foldable-only smoothing, AdamW fits weight and activation scales for 1,000 layer-wise and 1,000 block-wise updates with a fixed activation zero-point. The launcher builds missing native dependencies, packs the reconstructed checkpoint, and evaluates it on val2017 with folded smoothing and the native CUTLASS backend. Outputs include `layerwise/quantized.pt`, `block/quantized.pt`, `packed.pt` and `coco_metrics.json`. The latency benchmark is separate from this AP evaluation.

See the [W4A16 example](Detector2D/w4a16/README.md) and [W4A4 example](Detector2D/w4a4/README.md) for calibration, reconstruction and COCO AP evaluation. To pack a completed W4A4 run with foldable-only smoothing, use:

```bash
python -m Detector2D.pack --input "$W4A4_CALIBRATION_DIR" --output "$PACKED_MODEL"
```

The following benchmark accepts the original W4A16 run directory or its quantized.pt and the compiled W4A4 packed.pt. The validation split is read-only. A readable COCO val2017 image directory is sufficient; annotations are only needed for AP evaluation.

If calibration cannot open the COCO annotations, run the following from the repository root. The helper checks both instances JSON files and a few JPEGs in each split. It can reuse annotations or create a compatible view outside the dataset. Add `--download-missing` to allow downloading official annotations into the local cache. Unreadable images still require a readable source.

```bash
COCO_ROOT=$(python scripts/prepare_coco.py --root "$HOME/InlierQ/data/coco") && export COCO_ROOT
```

## Timing and memory

Run the same detector and COCO validation inputs across all three deployments. This reads the calibrated artifacts and does not recalibrate. On each invocation the runner prints the chosen paths. If omitted, each path is selected independently by artifact modification time from matching runs under `results/`.

```bash
GPU=0 bash scripts/benchmark.sh --model faster_rcnn --data "$COCO_ROOT"
```

Use `--model retinanet` for the RegNet detector. To pin the exact pair of calibration runs, pass `--w4a16 "$W4A16_RUN" --w4a4 "$W4A4_RUN"`. The first directory must contain `quantized.pt` and the second `packed.pt`; direct file paths also work. Use `--results-dir` for a different artifact root. Each run writes and prints a Markdown efficiency table (`comparison.md`) alongside machine-readable results. Model MiB counts unique parameter and buffer storage. The two memory savings columns compare model storage and timed peak allocation separately against FP16 eager.

By default the benchmark samples 100 unique images with seed 1005 and uses 20 warmup iterations. To reproduce an earlier image list, add `--replay "$PREVIOUS_RUN"`. Previous folded chain benchmarks and this repository's manifest format are supported. To perform a smoke test, add `--images 5`. Use `--rounds 3` to rotate all three deployments through all three timing positions.

Before timing, the benchmark checks W4A4 CUTLASS and fused INT4 numerical agreement on up to five of the selected images. Numerical checks run in a separate process. Each timed deployment also runs in a fresh process. The timer includes detector forward, detection heads, NMS and output materialization; JPEG decoding, preprocessing, input transfer and graph preparation are excluded. Peak MiB measures PyTorch allocated GPU memory during the timed images.

Each run writes comparison.csv, summary.json, the image manifest and per-image measurements under results/. Latency benchmarking does not compute AP.