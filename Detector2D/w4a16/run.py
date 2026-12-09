"""Calibrate or evaluate an InlierQ W4A16 detector on COCO."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from Detector2D.detector_common import (
    MODELS,
    calibration_indices,
    coco_scores,
    load_detector,
    objective,
    prepare_sample,
    write_json,
)
from Detector2D.w4a16.core import (
    DEFAULT_GROUP_SIZE,
    DEFAULT_INLIER_RATIO,
    AWQConv,
    InlierPatchStatistics,
    search_grids,
)


def collect_stats(model, op, name, stats, image, meta, kind, inlier_ratio=DEFAULT_INLIER_RATIO):
    """Capture all calls to this layer before pairing their outputs with gradients."""
    calls = []
    with op.register_forward_hook(lambda module, args, output: calls.append((args[0], output))):
        loss = objective(model, image, meta, kind)
    if not calls:
        raise RuntimeError(f"Layer never executed: {name}")
    gradients = torch.autograd.grad(loss, [output for _, output in calls], allow_unused=True)
    for (inputs, output), gradient in zip(calls, gradients):
        stats.add(inputs, output, gradient, inlier_ratio)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backend",
        choices=("reference", "native"),
        default="reference",
        help="Inference backend for eval",
    )
    parser.add_argument("phase", choices=["calibrate", "eval"])
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mmdet-root", type=Path, help="Optional MMDetection v2.28.2 checkout")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/coco")
    parser.add_argument(
        "--checkpoint", type=Path, help="Optional local FP checkpoint; otherwise official URL"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1005)
    parser.add_argument(
        "--reference-settings", type=Path, help="Replay saved calibration image IDs in order"
    )
    parser.add_argument(
        "--group-size",
        type=int,
        help=f"Weights per affine group for calibration (default: {DEFAULT_GROUP_SIZE})",
    )
    parser.add_argument(
        "--inlier-ratio",
        type=float,
        help=f"Fraction of ranked output sites kept by InlierQ (default: {DEFAULT_INLIER_RATIO})",
    )
    parser.add_argument(
        "--alpha-steps",
        type=int,
        help="Override the AWQ grid with this many intervals in [0, 1], including both endpoints",
    )
    parser.add_argument(
        "--clip-steps",
        type=int,
        help="Override the AWQ grid with this many ratios from 1 to 0.5 inclusive",
    )
    parser.add_argument("--limit", type=int, help="Smoke eval only: no AP reported")
    args = parser.parse_args()
    if args.phase != "eval" and args.backend != "reference":
        parser.error("--backend native applies to eval only")
    if args.phase != "calibrate" and (
        args.reference_settings or args.group_size is not None or args.inlier_ratio is not None
    ):
        parser.error(
            "--reference-settings, --group-size and --inlier-ratio apply to calibration only"
        )
    if args.phase == "calibrate":
        if args.inlier_ratio is None:
            args.inlier_ratio = DEFAULT_INLIER_RATIO
        if not 0 < args.inlier_ratio <= 1:
            parser.error("--inlier-ratio must be in (0, 1]")
        if args.group_size is None:
            args.group_size = DEFAULT_GROUP_SIZE
        if args.group_size < 1:
            parser.error("--group-size must be positive")
    if (
        args.samples < 1
        or (args.alpha_steps is not None and args.alpha_steps < 1)
        or (args.clip_steps is not None and args.clip_steps < 2)
    ):
        parser.error("Invalid search/sample counts")
    return args


def calibration_plan(args, image_ids, fp_hash):
    grid = {
        name: values.tolist()
        for name, values in search_grids(args.alpha_steps, args.clip_steps).items()
    }
    return {
        "model": args.model,
        "method": "inlierq",
        "fp_state_sha256": fp_hash,
        "seed": args.seed,
        "image_ids": image_ids,
        "keep": args.inlier_ratio,
        "saliency": f"Eq9 gradient L1, top {100 * args.inlier_ratio:g}%",
        "selection_site": "Conv output sites; corresponding full input patches",
        "group_size": args.group_size,
        "search_grid": grid,
        "alpha_candidates": len(grid["alpha"]),
        "clip_candidates": len(grid["clip"]),
        "quantization": f"backbone and FPN Conv W4 group{args.group_size} affine; head FP16",
        "objective": "label-free foreground top500 NLL; Faster RCNN uses detached FP proposals",
        "algorithm": "independent FP layer calibration; exact patch Gram; scale then clipping",
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }


def calibrate(model, dataset, norm, args, output_dir, fp_hash):
    indices = calibration_indices(dataset, args, fp_hash)

    plan = calibration_plan(args, [dataset.ids[i] for i in indices], fp_hash)
    write_json(output_dir / "settings.json", plan)
    print(
        f"InlierQ g{args.group_size}: {len(indices)} images, {plan['keep']:.1%} of sites, "
        f"{plan['alpha_candidates']} alpha candidates, {plan['clip_candidates']} clipping candidates per group",
        flush=True,
    )

    # Collect every layer's statistics on the same FP model; install weights only for evaluation.
    layers = {
        name: layer
        for name, layer in model.named_modules()
        if isinstance(layer, nn.Conv2d) and name.startswith(("backbone.", "neck."))
    }
    packed_layers = {}
    reports = []
    for layer_number, (name, layer) in enumerate(layers.items(), start=1):
        stats = InlierPatchStatistics(layer)
        for image_number, index in enumerate(indices, start=1):
            image, meta = prepare_sample(dataset, index, norm, grad=True)
            collect_stats(model, layer, name, stats, image, meta, args.model, args.inlier_ratio)
            del image
            print("capture", name, image_number, "/", len(indices), flush=True)
        weight, scale, report = stats.search(args.alpha_steps, args.clip_steps, args.group_size)
        packed_layers[name] = {"weight": weight.cpu(), "scale": scale.cpu()}
        reports.append(dict(layer=name, **report))
        del stats, weight, scale
        torch.cuda.empty_cache()
        write_json(output_dir / "calibration_report.json", reports)
        print("calibrated", layer_number, "/", len(layers), name, report, flush=True)
    checkpoint_path = output_dir / "quantized.pt"
    torch.save({"model": args.model, "layers": packed_layers, "settings": plan}, checkpoint_path)
    print("Calibration complete:", checkpoint_path)


def load_quantized_layers(model, checkpoint_path, model_name, fp_hash):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["model"] != model_name:
        raise ValueError("Model mismatch")
    settings = checkpoint["settings"]
    if settings.get("method", "inlierq") != "inlierq":
        raise ValueError("Expected an InlierQ W4A16 checkpoint")
    if settings["fp_state_sha256"] != fp_hash:
        raise ValueError("FP checkpoint mismatch")
    for name, state in checkpoint["layers"].items():
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        layer = getattr(parent, child_name)
        weight = state["weight"].to(layer.weight)
        scale = state["scale"].to(layer.weight)
        setattr(parent, child_name, AWQConv(layer, weight, scale))
    return settings


def evaluate(model, dataset, norm, args, output_dir, fp_hash):
    from mmcv.runner import wrap_fp16_model

    if args.backend == "native":
        from Detector2D.native.layers import install_state
        from Detector2D.native.selftest import verify

        verify("w4a16")
        saved = torch.load(output_dir / "quantized.pt", map_location="cpu", weights_only=True)
        install_state(model, "w4a16", saved, args.model, fp_hash)
        settings = saved["settings"]
        del saved
    else:
        settings = load_quantized_layers(model, output_dir / "quantized.pt", args.model, fp_hash)
    wrap_fp16_model(model)
    scores = coco_scores(model, dataset, norm, args.limit)
    if scores is not None:
        metrics = {
            "model": args.model,
            "method": "inlierq",
            # The earliest InlierQ checkpoints predate this field and used groups of 128.
            "group_size": settings.get("group_size", 128),
            "keep": settings["keep"],
            **scores,
        }
        metrics["backend"] = args.backend
        filename = "w4a16_native_metrics.json" if args.backend == "native" else "w4a16_metrics.json"
        write_json(output_dir / filename, metrics)
        print(json.dumps(metrics, indent=2))


def main():
    args = parse_args()
    from torchvision.datasets import CocoDetection

    root = args.data.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    if output_dir == root or root in output_dir.parents:
        raise ValueError("Output must be outside dataset")
    if args.phase == "calibrate" and output_dir.exists():
        raise FileExistsError("Use a new calibration output")
    if args.phase == "eval" and not (output_dir / "quantized.pt").is_file():
        raise FileNotFoundError(f"Missing W4A16 checkpoint in {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model, norm, fp_hash = load_detector(args)

    split = "train2017" if args.phase == "calibrate" else "val2017"
    annotations = root / "annotations" / f"instances_{split}.json"
    dataset = CocoDetection(str(root / split), str(annotations))
    if args.phase == "calibrate":
        calibrate(model, dataset, norm, args, output_dir, fp_hash)
    else:
        evaluate(model, dataset, norm, args, output_dir, fp_hash)


if __name__ == "__main__":
    main()
