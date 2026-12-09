"""Fit smoothing and quantizer scales from inlier patches in the FP detector."""

from contextlib import ExitStack

import torch

from Detector2D import detector_common as detector
from Detector2D.w4a4 import checkpoints
from Detector2D.w4a4.inliers import InlierBank
from Detector2D.w4a4.quantization import (
    FIXED_ZERO_POINT,
    WEIGHT_SCALE_POLICY,
    calibrate_layer,
)
from Detector2D.w4a4.selection import GaussianInliers, selection_report


from Detector2D.w4a4.smoothing_policy import smoothing_edges


def collect_image(model, banks, image, meta, model_name, rule):
    calls = []

    def capture(op, args, output):
        calls.append((op, args[0], output))
        # ResNet may modify the following branch in-place. Preserve the actual Conv output
        # as the reconstruction target, and keep its gradient connected to the objective.
        return output.clone()

    with ExitStack() as stack:
        for op in banks:
            stack.enter_context(op.register_forward_hook(capture))
        loss = detector.objective(model, image, meta, model_name)
    if set(banks) != {op for op, _, _ in calls}:
        raise RuntimeError("A requested layer did not execute for this image")
    grads = torch.autograd.grad(loss, [out for _, _, out in calls], allow_unused=True)
    for (op, inputs, outputs), gradient in zip(calls, grads):
        banks[op].add(inputs, outputs, gradient, rule)


def calibrate(model, dataset, norm, fingerprint, args):
    rule = GaussianInliers(args.inlier_threshold)
    print(f"Inlier selection: {rule.settings()}", flush=True)
    indices = detector.calibration_indices(dataset, args, fingerprint)

    precisions = checkpoints.layer_precisions(model, args.model)
    bits = checkpoints.w4_activation_bits(precisions)
    layers = [(name, model.get_submodule(name)) for name in bits]
    # Keep the RNG streams of unchanged layers aligned with previous calibration runs.
    layer_seeds = {
        name: args.seed + idx for idx, name in enumerate(checkpoints.quantized_layers(model))
    }
    for name in bits:
        if name not in layer_seeds:
            layer_seeds[name] = args.seed + len(layer_seeds)
    for label in ("FP16", "W4A16"):
        print(
            f"{label} layers: " + ", ".join(n for n, p in precisions.items() if p == label),
            flush=True,
        )
    alphas = [i / 10 for i in range(11)]
    enabled = {c for _, c in smoothing_edges(model, bits)}
    print(
        f"Smoothing enabled on {len(enabled)}/{len(bits)} W4 inputs; other inputs use the raw activation range.",
        flush=True,
    )
    settings = {
        "smoothing_policy": "foldable_only",
        "smoothing_enabled_layers": sorted(enabled),
        "smoothing_disabled_layers": sorted(set(bits) - enabled),
        "format": checkpoints.FORMAT,
        "model": args.model,
        "seed": args.seed,
        "fp_state_sha256": fingerprint,
        "image_ids": [dataset.ids[i] for i in indices],
        "layers": [name for name, _ in layers],
        "inlier_selection": rule.settings(),
        "scope": "FP16 stem and final classification/regression predictors; W4 backbone/neck and downsampling Conv2d",
        "bits": checkpoints.MIXED_BITS,
        "precision_by_layer": precisions,
        "activation_bits_by_layer": bits,
        "weight_quantizer": "per-output-channel symmetric [-7, 7]",
        "activation_quantizer": "A4: static per-tensor affine [0, 15]; A16: FP16 smoothed input",
        "smoothing_alphas": alphas,
        "optimizer": "AdamW",
        "adamw_steps_per_a4_layer": args.steps,
        "adamw_steps_per_a16_layer": args.steps,
        "lr_log_scale": args.lr,
        "zero_point_policy": FIXED_ZERO_POINT,
        "trainable": "W4 and A4 log scales",
        "weight_scale_policy": WEIGHT_SCALE_POLICY,
        "weight_decay": 0.0,
        "patch_capacity": args.patch_capacity,
        "patch_batch": args.patch_batch,
        "layers_per_pass": args.layers_per_pass,
        "range_sites": "all selected sites",
        "reconstruction_sites": "uniform reservoir of selected sites"
        if args.patch_capacity
        else "all selected sites",
    }
    states, reports = {}, []
    detector.write_json(args.output / "settings.json", settings)
    for start in range(0, len(layers), args.layers_per_pass):
        group = layers[start : start + args.layers_per_pass]
        banks = {op: InlierBank(op, args.patch_capacity, layer_seeds[name]) for name, op in group}
        print(f"Collecting {', '.join(name for name, _ in group)}", flush=True)
        for number, idx in enumerate(indices, start=1):
            image, meta = detector.prepare_sample(dataset, idx, norm, grad=True)
            collect_image(model, banks, image, meta, args.model, rule)
            if number == 1 or number % 8 == 0 or number == len(indices):
                print(f"  calibration image {number}/{len(indices)}", flush=True)
        for i, (name, op) in enumerate(group):
            bank = banks.pop(op)
            if not bank.count:
                raise ValueError(
                    f"No selected sites across calibration images for layer {name}: {rule}, {dict(bank.audit)}"
                )
            states[name], report = calibrate_layer(
                op,
                bank,
                alphas=alphas,
                steps=args.steps,
                batch=args.patch_batch,
                lr=args.lr,
                seed=layer_seeds[name],
                activation_bits=bits[name],
                smoothing_enabled=name in enabled,
            )
            reports.append(
                {"layer": name, **report, "selection_audit": selection_report(bank.audit)}
            )
            del bank
            detector.write_json(args.output / "calibration_report.json", reports)
            alpha_label = str(report["alpha"]) if name in enabled else "disabled"
            print(
                f"[{start + i + 1}/{len(layers)}] {name} {report['precision']}: alpha={alpha_label}, "
                f"MSE {report['initial_mse']:.6g} -> {report['final_mse']:.6g} "
                f"({report['adamw_steps']} AdamW steps)",
                flush=True,
            )
    detector.write_json(args.output / "calibration_report.json", reports)
    path = args.output / "quantized.pt"
    torch.save({"format": checkpoints.FORMAT, "settings": settings, "layers": states}, path)
    print(f"Calibration complete: {path}", flush=True)
