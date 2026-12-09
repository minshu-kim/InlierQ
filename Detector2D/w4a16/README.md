# InlierQ W4A16

For each backbone or FPN Conv2d call, sum the absolute task gradients across output channels and keep the highest-scoring 5% of spatial sites in each image (rounded up). Their corresponding input patches supply both the mean channel magnitudes and the Gram matrices used to evaluate reconstruction error.

1. Search 20 scale exponents from 0 to 0.95 in steps of 0.05.
2. With the channel scale fixed, search 10 clipping ratios from 1.0 to 0.55 in steps of 0.05 for each weight group.
3. Apply 4-bit affine quantization in groups of 64 weights within each output channel. Inference uses FP16 activations. The detection heads retain FP16 weights.

## Run the stages separately

```bash
export OUTPUT_DIR="$PWD/results/faster_rcnn_w4a16_seed1005"
GPU=0 bash Detector2D/w4a16/run.sh faster_rcnn calibrate
GPU=0 bash Detector2D/w4a16/run.sh faster_rcnn eval
```

Use `retinanet` for the RegNet detector. Set `REFERENCE_SETTINGS` to a saved calibration settings file to replay its COCO image IDs. `GROUP_SIZE` and `INLIER_RATIO` override the defaults. Full validation writes `w4a16_metrics.json` with scores on the 0–100 scale.

[core.py](core.py) implements site selection, patch statistics and both searches. [run.py](run.py) collects gradients and installs the calibrated weights for evaluation.
