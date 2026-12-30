# Inlier-Centric Post-Training Quantization for Object Detection

This repository contains the official implementation of InlierQ, 26' ICLR: https://proceedings.iclr.cc/paper_files/paper/2026/file/e538b85e58030aabb69945990b7f4139-Paper-Conference.pdf

## What is Inlier?
We define an inlier as an activation vector at a spatial location where perturbing that vector has a strong effect on the detector’s predictions. At each layer, InlierQ computes a saliency score for each vector. For more details, please see our paper.

## Our Calibration using Inliers
- **W4A16 with AWQ**: We tune AWQ channel scales and per-group weight clipping thresholds to minimize reconstruction error on the selected inlier activation vectors.
- **W4A4 with SmoothQuant**: We choose smoothing scales over inliers, and then refine weight and activation quantization scales through layer-wise and block-wise reconstruction.

## Code

### [2D Object Detection](Detector2D/)

Both recipes support Faster R-CNN with ResNet-50 and RetinaNet with RegNet-3.2GF on COCO.

| Recipe | Implementation | Calibration and validation |
| --- | --- | --- |
| W4A16 with AWQ | [Detector2D/w4a16](Detector2D/w4a16/) | [calib_det2d_w4a16.sh](scripts/calib_det2d_w4a16.sh) |
| W4A4 with SmoothQuant | [Detector2D/w4a4](Detector2D/w4a4/) | [calib_det2d_w4a4.sh](scripts/calib_det2d_w4a4.sh) |


## TODO
- [ ] Inference Optimization
- [ ] Add W4A8 support
- [ ] Add W8A8 support
- [ ] Add 3D Object Detection support

## Citation

```bibtex
@inproceedings{kim2026inlier,
  title={Inlier-centric post-training quantization for object detection models},
  author={Kim, Minsu and Lee, Dongyeun and Yu, Jaemyung and Kim, Giseop and Kim, Junmo and others},
  booktitle={International Conference on Learning Representations},
  volume={2026},
  pages={141556--141567},
  year={2026}
}
```
