"""Calibrate or evaluate an InlierQ W4A4 COCO detector."""

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from Detector2D import detector_common as detector
from Detector2D.w4a4 import block_reconstruction, checkpoints
from Detector2D.w4a4.calibration import calibrate
from Detector2D.w4a4.quantization import (
    FIXED_ZERO_POINT,
)
from Detector2D.w4a4.selection import (
    GaussianInliers,
)

DEFAULT_ADAMW_STEPS = 1_000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for name in ("calibrate", "reconstruct", "eval"):
        phase = phases.add_parser(name)
        if name == "eval":
            phase.add_argument("--backend", choices=("reference", "native"), default="reference")
        phase.add_argument("--model", choices=detector.MODELS, required=True)
        phase.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/coco")
        phase.add_argument("--mmdet-root", type=Path, help="Optional MMDetection v2.28.2 checkout")
        phase.add_argument(
            "--checkpoint", type=Path, help="Local FP checkpoint (default: official model URL)"
        )
        phase.add_argument("--output", type=Path, required=True)
        if name in ("calibrate", "reconstruct"):
            phase.add_argument(
                "--inlier-threshold",
                type=float,
                default=0.9,
                help="Minimum posterior for the higher-mean GMM component (default: 0.9)",
            )
        if name == "reconstruct":
            phase.add_argument(
                "--source-run",
                type=Path,
                required=True,
                help="Layer-wise checkpoint with matching inlier selection",
            )
            phase.add_argument(
                "--block-steps",
                type=int,
                default=DEFAULT_ADAMW_STEPS,
                help="AdamW updates per trainable block (default: %(default)s)",
            )
            phase.add_argument("--block-lr", type=float, default=0.001)
            phase.add_argument(
                "--cache-dir",
                type=Path,
                help="Optional scratch directory for one block's activation pairs; default: host RAM",
            )
            continue
        if name != "calibrate":
            phase.add_argument(
                "--limit", type=int, help="Run a smoke evaluation without computing AP"
            )
            continue
        phase.add_argument("--samples", type=int, default=64)
        phase.add_argument("--seed", type=int, default=1005)
        phase.add_argument(
            "--steps",
            type=int,
            default=DEFAULT_ADAMW_STEPS,
            help="AdamW updates per W4 layer (default: %(default)s)",
        )
        phase.add_argument(
            "--lr", type=float, default=0.01, help="Learning rate for W4 and A4 log scales"
        )
        phase.add_argument(
            "--patch-capacity",
            type=int,
            default=4096,
            help="Cached inlier patches per layer; 0 keeps all on CPU",
        )
        phase.add_argument(
            "--patch-batch", type=int, default=128, help="Patches per reconstruction step"
        )
        phase.add_argument(
            "--layers-per-pass",
            type=int,
            default=4,
            help="Layers captured per detector forward/backward",
        )
        phase.add_argument(
            "--reference-settings", type=Path, help="Replay calibration image IDs from a saved run"
        )
    args = parser.parse_args()
    if args.phase in ("calibrate", "reconstruct"):
        try:
            GaussianInliers(args.inlier_threshold)
        except ValueError as error:
            parser.error(str(error))
    if args.phase == "calibrate":
        if (
            min(
                args.samples,
                args.steps,
                args.patch_batch,
                args.layers_per_pass,
            )
            < 1
        ):
            parser.error("Sample, step, patch and layer counts must be positive")
        if args.patch_capacity < 0:
            parser.error("--patch-capacity must be nonnegative")
        if not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("Use positive finite learning rates")
    elif args.phase == "reconstruct":
        if args.block_steps < 1 or not math.isfinite(args.block_lr) or args.block_lr <= 0:
            parser.error("Use a positive block step count and positive finite learning rates")
    elif args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def main():
    args = parse_args()
    from torchvision.datasets import CocoDetection

    args.output = args.output.expanduser().resolve()
    root = args.data.expanduser().resolve()
    if args.output == root or root in args.output.parents:
        raise ValueError("Output must be outside the dataset")
    if args.phase == "eval" and not (args.output / "quantized.pt").is_file():
        raise FileNotFoundError(f"Missing W4A4 checkpoint in {args.output}")
    if args.phase == "reconstruct":
        rule = GaussianInliers(args.inlier_threshold)
        args.source_run = args.source_run.expanduser().resolve()
        if not (args.source_run / "quantized.pt").is_file():
            raise FileNotFoundError(f"Missing layer-wise checkpoint in {args.source_run}")
        if args.output == args.source_run or args.source_run in args.output.parents:
            raise ValueError("Write reconstruction to a new directory outside the source run")
        if args.cache_dir is not None:
            args.cache_dir = args.cache_dir.expanduser().resolve()
            if args.cache_dir == root or root in args.cache_dir.parents:
                raise ValueError("Scratch cache must be outside the dataset")
        print(f"Starting block reconstruction from {args.source_run}", flush=True)
    args.output.mkdir(parents=True, exist_ok=args.phase == "eval")
    seed = getattr(args, "seed", 1005)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model, norm, fingerprint = detector.load_detector(args)
    split = "train2017" if args.phase in ("calibrate", "reconstruct") else "val2017"
    dataset = CocoDetection(
        str(root / split), str(root / "annotations" / f"instances_{split}.json")
    )
    if args.phase == "calibrate":
        calibrate(model, dataset, norm, fingerprint, args)
        return

    from mmcv.runner import wrap_fp16_model

    if args.phase == "reconstruct":
        source = torch.load(args.source_run / "quantized.pt", map_location="cpu", weights_only=True)
        cfg = source["settings"]
        if (
            source.get("format") != checkpoints.FORMAT
            or cfg.get("reconstruction")
            or cfg.get("inlier_selection") != rule.settings()
        ):
            raise ValueError(
                "Expected a layer-wise checkpoint with the requested selection settings"
            )
        student, _, student_hash = detector.load_detector(args)
        if cfg.get("zero_point_policy") != FIXED_ZERO_POINT:
            print(
                "Using an older layer-wise checkpoint: block reconstruction will freeze its saved zero-points.",
                flush=True,
            )
        checkpoints.install(student, source, args.model, student_hash)
        wrap_fp16_model(student)
        student.eval().requires_grad_(False)
        block_reconstruction.reconstruct(model, student, source, dataset, norm, fingerprint, args)
        return

    saved = torch.load(args.output / "quantized.pt", map_location="cpu", weights_only=True)
    if args.backend == "native":
        from Detector2D.native.layers import install_state
        from Detector2D.native.selftest import verify

        verify("w4a4")
        bits_label = install_state(model, "w4a4", saved, args.model, fingerprint)[
            "precision_policy"
        ]
        if saved["settings"].get("smoothing_policy") == "foldable_only":
            from Detector2D.native.smooth_fold import fold_model

            fold_model(model)
    else:
        bits_label = checkpoints.install(model, saved, args.model, fingerprint)
    wrap_fp16_model(model)
    scores = detector.coco_scores(model, dataset, norm, args.limit)
    if scores is None:
        return
    settings = saved["settings"]
    block = settings.get("reconstruction", {})
    metrics = {
        "model": args.model,
        "method": "inlierq-smooth-block" if block else "inlierq-smooth",
        "bits": bits_label,
        **scores,
    }
    if "inlier_selection" in settings:
        metrics["inlier_selection"] = settings["inlier_selection"]
    for name, stage in (("layerwise", settings), ("block", block)):
        for key in ("weight_scale_policy", "zero_point_policy"):
            if key in stage:
                metrics[f"{name}_{key}"] = stage[key]
    filename = "w4a4_native_metrics.json" if args.backend == "native" else "w4a4_metrics.json"
    metrics["backend"] = args.backend
    detector.write_json(args.output / filename, metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
