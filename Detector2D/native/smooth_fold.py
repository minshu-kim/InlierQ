"""Fold calibrated input smoothing into single-consumer bottleneck producers."""

import torch
from torch import nn

from Detector2D.w4a4.smoothing_policy import smoothing_edges
from Detector2D.native.layers import TensorCoreConv
from Detector2D.w4a4.quantization import W4A16Conv


def fold_edge(producer, consumer):
    """The consumer's stored weights already contain the input-channel factor."""
    if getattr(consumer, "input_smooth_folded", False):
        raise ValueError("Input smoothing was already folded")
    scale = consumer.smooth.detach().float().reshape(-1)
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Expected finite positive smoothing factors")
    if isinstance(producer, TensorCoreConv):
        if scale.numel() != producer.shape[0]:
            raise ValueError("Output/input channel count mismatch")
        step = producer.weight_scale / scale
        bias = producer.bias / scale
        if not torch.isfinite(step).all() or not (step > 0).all() or not torch.isfinite(bias).all():
            raise ValueError("Unrepresentable producer scale/bias")
        # Rebind buffers. CPU artifact tensors can share storage with installed modules.
        producer.weight_scale, producer.bias = step.contiguous(), bias.contiguous()
    elif isinstance(producer, W4A16Conv):
        op = producer.op
        if scale.numel() != op.out_channels:
            raise ValueError("Output/input channel count mismatch")
        weight = (op.weight.detach().float() / scale[:, None, None, None]).to(op.weight)
        bias = None if op.bias is None else (op.bias.detach().float() / scale).to(op.bias)
        if not torch.isfinite(weight.half()).all() or (
            bias is not None and not torch.isfinite(bias.half()).all()
        ):
            raise ValueError("Folded W4A16 parameters overflow FP16")
        op.weight = nn.Parameter(weight, requires_grad=False)
        if bias is not None:
            op.bias = nn.Parameter(bias, requires_grad=False)
    else:
        raise TypeError("Unsupported smoothing producer")
    consumer.input_smooth_folded = True


@torch.no_grad()
def fold_model(model):
    """Only visit the two private main-branch edges of known MMDetection blocks."""
    if getattr(model, "_smooth_fold_report", None) is not None:
        return model._smooth_fold_report
    kinds = (TensorCoreConv, W4A16Conv)
    folded = []
    reasons = {
        n: "no verified exclusive producer (input, branch, or unsupported topology)"
        for n, m in model.named_modules()
        if isinstance(m, kinds)
    }
    disabled = sorted(
        n for n in reasons if getattr(model.get_submodule(n), "input_smoothing_disabled", False)
    )
    for p, c in smoothing_edges(model, set(reasons)):
        if c not in disabled:
            fold_edge(model.get_submodule(p), model.get_submodule(c))
            folded.append({"producer": p, "consumer": c})
            del reasons[c]
    for n in disabled:
        del reasons[n]
    report = {
        "folded": folded,
        "retained_input_smoothing": reasons,
        "disabled_at_calibration": disabled,
    }
    model._smooth_fold_report = report
    return report
