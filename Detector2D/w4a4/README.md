# InlierQ W4A4

The FP detector supplies task gradients. For each image and output map, fit a two-component Gaussian mixture by EM to the channel L1 gradient scores. Select locations with posterior probability at least 0.9 under the higher-mean component. Constant or unused maps contribute no sites. A layer or trainable block with no selected sites across its calibration images reports an error.

## Precision and optimization

| Layers | Precision |
| --- | --- |
| Input stem and final classification/regression predictors | FP16 |
| Strided Conv2d and residual downsampling projections, except the stem | W4A16 |
| Remaining backbone and FPN Conv2d, including stride-one lateral and output convolutions | W4A4 |
| Remaining detector head operations | Standard FP16 evaluation path |

FPN interpolation has no convolution weights. The stride rule also applies to extra stride-two pyramid levels.

Smoothing is enabled only on single-consumer bottleneck edges that can be folded at deployment. Other input scales stay at one.

1. Search the smoothing exponent from 0 to 1 in steps of 0.1 using the selected patches. The per-layer reservoir holds up to 4,096 patches by default.
2. Optimize W4 per-channel weight scales and, for A4 layers, the per-tensor activation scale using AdamW for 1,000 updates per layer (learning rate 0.01). Activation zero-points stay fixed.
3. Refine the same parameters for 1,000 updates per trainable block (learning rate 0.001). The student receives activations from the quantized upstream blocks. The target is the FP block output at the selected sites. Retain an update only when it improves the block's cached reconstruction error.

## Run the stages separately

```bash
export SOURCE_RUN="$PWD/results/faster_rcnn_w4a4_layerwise"
OUTPUT_DIR="$SOURCE_RUN" GPU=0 bash Detector2D/w4a4/run.sh faster_rcnn calibrate
export OUTPUT_DIR="$PWD/results/faster_rcnn_w4a4_block"
GPU=0 bash Detector2D/w4a4/run.sh faster_rcnn block-only
GPU=0 bash Detector2D/w4a4/run.sh faster_rcnn eval
```

For a fresh end-to-end run, unset `SOURCE_RUN` and use `all`. Full evaluation writes `w4a4_metrics.json`. To test the workflow without measuring AP, use a new output directory and set `SAMPLES=2 STEPS=2 BLOCK_STEPS=2 LIMIT=8`. Very small calibration subsets can yield no inliers for a layer.

[selection.py](selection.py) fits the GMM. [calibration.py](calibration.py) collects patches, [quantization.py](quantization.py) fits layer scales, and [block_reconstruction.py](block_reconstruction.py) refines them. [checkpoints.py](checkpoints.py) defines the precision map and can replay earlier InlierQ checkpoints with their recorded precision.
