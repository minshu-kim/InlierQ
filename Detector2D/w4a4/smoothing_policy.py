"""One definition of the single-consumer edges used by calibration and deployment."""

import torch
from torch import nn


def smoothing_edges(model, quantized):
    """Yield verified private main-branch edges between quantized convolutions."""
    for name, block in model.named_modules():
        cls = type(block)
        if (
            cls.__name__ != "Bottleneck"
            or cls.__module__
            not in {"mmdet.models.backbones.resnet", "mmdet.models.backbones.resnext"}
            or block.with_plugins
            or not isinstance(block.relu, nn.ReLU)
        ):
            continue
        for i in (1, 2):
            prefix = name + "." if name else ""
            p, c = prefix + f"conv{i}", prefix + f"conv{i + 1}"
            if (
                p in quantized
                and c in quantized
                and isinstance(getattr(block, f"norm{i}"), nn.Identity)
            ):
                yield p, c


def disabled_input(state):
    disabled = not state.get("smoothing_enabled", True)
    if disabled and not torch.equal(state["smooth"], torch.ones_like(state["smooth"])):
        raise ValueError("Disabled input smoothing requires a calibrated unit factor")
    return disabled


def skip_input(op):
    return getattr(op, "input_smooth_folded", False) or getattr(
        op, "input_smoothing_disabled", False
    )
