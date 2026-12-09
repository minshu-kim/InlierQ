"""Packed inference modules for the two existing InlierQ checkpoint formats."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from Detector2D.native import cutlass_ops
from Detector2D.w4a4.smoothing_policy import disabled_input, skip_input
from Detector2D.native.driver import launch
from Detector2D.w4a4 import checkpoints
from Detector2D.w4a4.quantization import FP16Layer, W4A16Conv


def ceildiv(a, b):
    return (a + b - 1) // b


def pack_awq(weight, group_size):
    """Losslessly encode already-dequantized weights at their FP16 inference precision."""
    if group_size < 1 or not torch.isfinite(weight.half()).all():
        raise ValueError("Invalid AWQ group size or nonfinite FP16 weight")
    flat = weight.detach().cpu().half().flatten(1)
    k = flat.shape[1]
    packed, tables = [], []
    for rows in flat.split(max(1, 262144 // k)):
        # Repeat a real value so the tail does not introduce a seventeenth level.
        pad = (-k) % group_size
        grouped = torch.cat((rows, rows[:, -1:].expand(-1, pad)), 1).reshape(-1, group_size)
        # CPU FP16 sort/compare support varies in older PyTorch versions.
        values, perm = grouped.float().sort(1)
        changes = F.pad((values[:, 1:] != values[:, :-1]).long(), (1, 0)).cumsum(1)
        if changes.max().item() >= 16:
            raise ValueError(
                "More than 16 FP16 values per group: incompatible checkpoint/group_size"
            )
        table = torch.zeros(len(grouped), 16).scatter_(1, changes, values).half()
        ids = torch.empty_like(changes).scatter_(1, perm, changes).reshape(len(rows), -1)[:, :k]
        ids = F.pad(ids.byte(), (0, k % 2))
        packed.append(ids[:, ::2] | (ids[:, 1::2] << 4))
        tables.append(table.reshape(len(rows), -1, 16))
    return torch.cat(packed), torch.cat(tables)


class ConvGeometry(nn.Module):
    def __init__(self, op):
        super().__init__()
        if (
            not isinstance(op, nn.Conv2d)
            or op.padding_mode != "zeros"
            or isinstance(op.padding, str)
        ):
            raise ValueError("Expected numeric zero-padded Conv2d")
        self.shape = tuple(op.weight.shape)
        self.stride, self.padding, self.dilation, self.groups = (
            op.stride,
            op.padding,
            op.dilation,
            op.groups,
        )

    def validate_input(self, x):
        if (
            x.ndim != 4
            or x.shape[1] != self.shape[1] * self.groups
            or x.dtype not in (torch.float16, torch.float32)
        ):
            raise ValueError("Expected matching NCHW FP16 or FP32 input")
        if x.device != self.packed.device:
            raise ValueError("Input and packed weights must be on the same device")


class PackedAWQConv(ConvGeometry):
    def __init__(self, op, state, group_size):
        super().__init__(op)
        scale = state["scale"].reshape(-1).float()
        if (
            state["weight"].shape != op.weight.shape
            or scale.numel() != op.in_channels
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Invalid AWQ weight or input scale")
        packed, levels = pack_awq(state["weight"], group_size)
        self.group_size = group_size
        device = op.weight.device
        self.register_buffer("packed", packed.to(device))
        self.register_buffer("levels", levels.to(device))
        self.register_buffer("scale", scale.to(device))
        self.register_buffer("bias", op.bias.detach().half() if op.bias is not None else None)

    def decoded_weight(self):
        if self.levels.dtype != torch.float16:
            raise RuntimeError("Packed AWQ decode requires its FP16 level table")
        weight = self.levels.new_empty(self.shape)
        size = weight.numel()
        launch(
            "decode_w4",
            (ceildiv(size, 256), 1, 1),
            256,
            self.packed,
            self.levels,
            weight,
            size,
            math.prod(self.shape[1:]),
            self.group_size,
        )
        return weight

    def forward(self, x):
        self.validate_input(x)
        scaled = (x / self.scale.to(x).reshape(1, -1, 1, 1)).half()
        # The only dense FP16 weight is temporary for this convolution.
        return F.conv2d(
            scaled,
            self.decoded_weight(),
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


def pack_s4(codes):
    """Pack OHWI signed nibbles into little-endian words with zero-padded channels."""
    if codes.dtype != torch.int8 or codes.min() < -8 or codes.max() > 7:
        raise ValueError("Expected signed 4-bit weight codes stored in int8")
    ordered = codes.permute(0, 2, 3, 1)
    ordered = F.pad(ordered, (0, (-ordered.shape[-1]) % 32)).reshape(*ordered.shape[:3], -1, 8)
    words = torch.zeros(ordered.shape[:-1], dtype=torch.int32, device=codes.device)
    for j in range(8):
        words |= (ordered[..., j].int() & 15) << (4 * j)
    return words.contiguous()


class TensorCoreConv(ConvGeometry):
    _launch = staticmethod(launch)

    def __init__(self, op, state):
        super().__init__(op)
        self.input_smoothing_disabled = disabled_input(state)
        codes = state["weight_codes"]
        if tuple(codes.shape) != self.shape:
            raise ValueError("Saved W4 kernel shape does not match Conv2d")
        self.zero = int(state["zero_point"].item())
        if not 0 <= self.zero <= 15 or self.zero != state["zero_point"].item():
            raise ValueError("Expected integer activation zero point in [0, 15]")
        device = op.weight.device
        for key, size in (
            ("smooth", op.in_channels),
            ("weight_scale", op.out_channels),
            ("activation_scale", 1),
        ):
            tensor = state[key].detach().reshape(-1).contiguous().float()
            if tensor.numel() != size or not torch.isfinite(tensor).all() or (tensor <= 0).any():
                raise ValueError(f"Invalid {key}")
            self.register_buffer(key, tensor.to(device))
        self.register_buffer("packed", pack_s4(codes).to(device))
        correction = (8 - self.zero) * codes.flatten(1).sum(1)
        self.register_buffer("correction", correction.to(device=device, dtype=torch.int32))
        bias = (
            op.bias.detach().float()
            if op.bias is not None
            else torch.zeros(op.out_channels, device=device)
        )
        self.register_buffer("bias", bias.contiguous())

        self.prepare_cutlass_filter()

    def prepare_cutlass_filter(self):
        self.register_buffer(
            "aligned_filter", cutlass_ops.pad_filter(self.packed, self.groups), persistent=False
        )

    def forward(self, x, next_conv=None):
        return self.from_packed(self.pack_activation(x), next_conv)

    def pack_activation(self, x):
        self.validate_input(x)
        if self.smooth.dtype != torch.float32 or self.activation_scale.dtype != torch.float32:
            raise ValueError("Activation packing requires FP32 quantizer metadata")
        x = x.contiguous()
        n, _, h, w = x.shape
        cg, words = self.shape[1], self.packed.shape[-1]
        qa = x.new_empty((n, h, w, self.groups, words), dtype=torch.int32)
        count = qa.numel()
        if max(count, x.numel()) >= 2**31:
            raise ValueError("Input exceeds native indexing limits")
        self._launch(
            "encode_folded_a4" if skip_input(self) else "encode_a4",
            (ceildiv(count, 256), 1, 1),
            256,
            x,
            self.smooth,
            self.activation_scale,
            qa,
            count,
            h * w,
            self.groups,
            cg,
            words,
            self.zero,
            int(x.dtype == torch.float16),
        )
        return qa

    def from_packed(self, qa, next_conv=None):
        return cutlass_ops.run(self, qa, next_conv)


def replace(model, name, wrapper):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent), child, wrapper)


@torch.no_grad()
def install(model, kind, path, model_name, fingerprint):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return install_state(model, kind, saved, model_name, fingerprint)


@torch.no_grad()
def install_state(model, kind, saved, model_name, fingerprint):
    settings = saved["settings"]
    if settings["fp_state_sha256"] != fingerprint:
        raise ValueError("FP checkpoint mismatch")
    states = saved["layers"]
    if kind == "w4a16":
        if saved["model"] != model_name or settings.get("method", "inlierq") != "inlierq":
            raise ValueError("Expected matching InlierQ AWQ checkpoint")
        if set(states) != set(checkpoints.quantized_layers(model)):
            raise ValueError("W4A16 checkpoint coverage mismatch")
        size = settings.get("group_size", 128)
        for name, state in states.items():
            replace(model, name, PackedAWQConv(model.get_submodule(name), state, size))
        return {
            "eval_path": "packed uint4 indices, per-group FP16 levels, transient FP16 conv",
            "group_size": size,
            "packed_w4_layers": list(states),
        }
    if kind != "w4a4":
        raise ValueError(f"Unknown native variant: {kind}")
    policy, bits, endpoints = checkpoints.validate_checkpoint(model, saved, model_name, fingerprint)
    for name in endpoints:
        replace(model, name, FP16Layer(model.get_submodule(name)))
    for name, bit in bits.items():
        cls = TensorCoreConv if bit == 4 else W4A16Conv
        replace(model, name, cls(model.get_submodule(name), states[name]))
    return {
        "eval_path": cutlass_ops.BACKEND,
        "smoothing_policy": settings.get("smoothing_policy", "legacy"),
        "smoothing_disabled_layers": sorted(n for n, v in states.items() if disabled_input(v)),
        "precision_policy": policy,
        "int4_mma_layers": [n for n, b in bits.items() if b == 4],
        "w4a16_exceptions": [n for n, b in bits.items() if b == 16],
        "fp16_endpoints": endpoints,
        "stage": "block" if settings.get("reconstruction") else "layerwise",
    }
