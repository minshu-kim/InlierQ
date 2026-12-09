"""Layer precision policies and replay of current and historical InlierQ checkpoints."""

import re

from torch import nn

from Detector2D.w4a4.quantization import FP16Layer, W4A4Conv, W4A16Conv
from Detector2D.w4a4.selection import GaussianInliers
from Detector2D.w4a4.smoothing_policy import smoothing_edges, disabled_input

LEGACY_FORMAT = "detector2d.inlierq.w4a4.v1"
V2_FORMAT = "detector2d.inlierq.w4a4.v2"
V2_BITS = "W4A4 + W4A16 (stem and residual downsampling)"
V3_FORMAT = "detector2d.inlierq.w4a4.v3"
V4_FORMAT = "detector2d.inlierq.w4a4.v4"
V5_FORMAT = "detector2d.inlierq.w4a4.v5"
FORMAT = "detector2d.inlierq.w4a4.v6"
MIXED_BITS = "W4A4 + W4A16 downsampling + FP16 input and output predictors"
V5_BITS = (
    "W4A4 + W4A16 downsampling and FPN lateral/output convs + FP16 input and output predictors"
)
OUTPUT_PREDICTORS = {
    "faster_rcnn": ("roi_head.bbox_head.fc_cls", "roi_head.bbox_head.fc_reg"),
    "retinanet": ("bbox_head.retina_cls", "bbox_head.retina_reg"),
}


def quantized_layers(model):
    layers = {
        name: op
        for name, op in model.named_modules()
        if isinstance(op, nn.Conv2d) and name.startswith(("backbone.", "neck."))
    }
    if not layers:
        raise ValueError("No backbone or neck Conv2d layers found")
    return layers


def v2_activation_bits(layers):
    """Reproduce the policy recorded by v2 checkpoints."""
    if "backbone.conv1" not in layers:
        raise ValueError("Expected the input stem backbone.conv1 for ResNet-50 or RegNetX-3.2GF")
    bits = dict.fromkeys(layers, 4)
    bits["backbone.conv1"] = 16
    for name, op in layers.items():
        # Both MMDetection backbones name residual blocks backbone.layer{stage}.{block}.
        block = re.fullmatch(r"backbone\.layer[0-9]+\.[0-9]+\.(.+)", name)
        if block and ("downsample" in block[1].split(".") or max(op.stride) > 1):
            bits[name] = 16
    return bits


def layer_precisions(model, model_name, *, fpn_a16=False):
    """Select the two output branches explicitly; module traversal order is not graph order."""
    endpoints = {"backbone.conv1", *OUTPUT_PREDICTORS[model_name]}
    precisions = {}
    for name, op in model.named_modules():
        if name in endpoints:
            if not isinstance(op, (nn.Linear, nn.Conv2d)):
                raise ValueError(f"Unexpected input/output layer type at {name}: {type(op)}")
            precisions[name] = "FP16"
        elif isinstance(op, nn.Conv2d):
            residual_projection = name.startswith("backbone.") and "downsample" in name.split(".")
            fpn_conv = fpn_a16 and name.startswith(("neck.lateral_convs.", "neck.fpn_convs."))
            if max(op.stride) > 1 or residual_projection or fpn_conv:
                precisions[name] = "W4A16"
            elif name.startswith(("backbone.", "neck.")):
                precisions[name] = "W4A4"
    missing = endpoints - precisions.keys()
    if missing:
        raise ValueError(f"Missing {model_name} input/output layers: {sorted(missing)}")
    return precisions


def w4_activation_bits(precisions):
    """Only W4 layers have packed weights and take part in smoothing calibration."""
    return {
        name: 4 if precision == "W4A4" else 16
        for name, precision in precisions.items()
        if precision != "FP16"
    }


def validate_checkpoint(model, checkpoint, model_name, fingerprint):
    version = checkpoint.get("format")
    if version not in (FORMAT, V5_FORMAT, V4_FORMAT, V3_FORMAT, V2_FORMAT, LEGACY_FORMAT):
        raise ValueError("Expected a Detector2D InlierQ W4A4 checkpoint")
    config = checkpoint["settings"]
    if config["model"] != model_name or config["fp_state_sha256"] != fingerprint:
        raise ValueError("Calibration model or FP checkpoint mismatch")
    fp16_layers = []
    if version in (FORMAT, V5_FORMAT, V4_FORMAT, V3_FORMAT):
        if version == V4_FORMAT or (
            version in (V5_FORMAT, FORMAT) and "inlier_selection" in config
        ):
            GaussianInliers.from_settings(config["inlier_selection"])
        elif version in (V5_FORMAT, FORMAT) and not 0 < config.get("keep", 0) <= 1:
            raise ValueError("Missing or invalid top-k selection fraction")
        precisions = layer_precisions(model, model_name, fpn_a16=version == V5_FORMAT)
        bits = w4_activation_bits(precisions)
        if config.get("precision_by_layer") != precisions:
            raise ValueError("The checkpoint precision map does not match the detector")
        fp16_layers = [name for name, precision in precisions.items() if precision == "FP16"]
        label = V5_BITS if version == V5_FORMAT else MIXED_BITS
    else:
        legacy_layers = quantized_layers(model)
        bits = (
            v2_activation_bits(legacy_layers)
            if version == V2_FORMAT
            else dict.fromkeys(legacy_layers, 4)
        )
        label = V2_BITS if version == V2_FORMAT else "W4A4"
    if version != LEGACY_FORMAT and config.get("activation_bits_by_layer") != bits:
        raise ValueError("The checkpoint activation precision map does not match the detector")
    if set(bits) != set(checkpoint["layers"]):
        raise ValueError("Calibrated W4 layers do not match the model")
    if config.get("smoothing_policy") == "foldable_only":
        enabled = {c for _, c in smoothing_edges(model, bits)}
        if enabled != set(config["smoothing_enabled_layers"]) or set(bits) - enabled != set(
            config["smoothing_disabled_layers"]
        ):
            raise ValueError("Checkpoint smoothing policy differs from the detector topology")
        for n, layer in checkpoint["layers"].items():
            if layer.get("smoothing_enabled") is not (n in enabled) or disabled_input(layer) != (
                n not in enabled
            ):
                raise ValueError(f"Invalid calibration smoothing state at {n}")
    for name, state in checkpoint["layers"].items():
        if state.get("activation_bits", 4 if version == LEGACY_FORMAT else None) != bits[name]:
            raise ValueError(f"Checkpoint activation precision mismatch at {name}")
        has_scale, has_zero = "activation_scale" in state, "zero_point" in state
        if (has_scale, has_zero) != (bits[name] == 4, bits[name] == 4):
            raise ValueError(f"Unexpected activation quantizer parameters at {name}")
    return label, bits, fp16_layers


def install(model, checkpoint, model_name, fingerprint):
    label, bits, fp16_layers = validate_checkpoint(model, checkpoint, model_name, fingerprint)
    for name in fp16_layers:
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, FP16Layer(model.get_submodule(name)))
    for name in bits:
        op = model.get_submodule(name)
        parent, _, child = name.rpartition(".")
        wrapper = W4A16Conv if bits[name] == 16 else W4A4Conv
        setattr(model.get_submodule(parent), child, wrapper(op, checkpoint["layers"][name]))
    return label
