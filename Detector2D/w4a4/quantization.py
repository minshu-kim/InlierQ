"""SmoothQuant simulation and layer reconstruction on calibration inliers."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from Detector2D.w4a4.smoothing_policy import disabled_input

FIXED_ZERO_POINT = "fixed_at_smoothed_inlier_minmax"
WEIGHT_SCALE_POLICY = "learn_per_output_channel_log_scale"


def smooth_scale(op, input_max, alpha):
    """Compute one SmoothQuant multiplier per input channel, including grouped Conv."""
    weight = (
        op.weight.detach()
        .float()
        .reshape(
            op.groups, op.out_channels // op.groups, op.in_channels // op.groups, *op.kernel_size
        )
    )
    weight_max = weight.abs().amax((1, 3, 4)).flatten()
    scale = input_max.clamp_min(1e-8).pow(alpha) / weight_max.clamp_min(1e-8).pow(1 - alpha)
    return torch.where((input_max > 0) & (weight_max > 0), scale.clamp(1e-5, 1e5), 1.0)


def smoothed_weight(op, smooth):
    """Apply input-channel smoothing to the original FP kernel, respecting Conv groups."""
    weight = op.weight.detach().float()
    if smooth is None:
        return weight
    factors = smooth.reshape(op.groups, 1, op.in_channels // op.groups, 1, 1)
    return (
        weight.reshape(op.groups, op.out_channels // op.groups, *weight.shape[1:]) * factors
    ).reshape_as(weight)


def w4_parameters(op, smooth):
    """Initialize one symmetric scale per output channel from the smoothed FP weights."""
    scaled = smoothed_weight(op, smooth)
    step = (scaled.flatten(1).abs().amax(1) / 7).clamp_min(1e-12)
    codes = (scaled / step[:, None, None, None]).round().clamp(-7, 7).to(torch.int8)
    return codes, step


def activation_parameters(low, high, smooth):
    """Initialize one affine quantizer from the full selected range after smoothing."""
    if smooth is not None:
        low, high = low / smooth, high / smooth
    lower = low.amin().clamp_max(0)
    upper = high.amax().clamp_min(0)
    step = ((upper - lower) / 15).clamp_min(1e-8)
    return step, (-lower / step).round().clamp(0, 15)


def round_ste(value):
    return value + (value.round() - value).detach()


class LearnableW4(nn.Module):
    """Requantize the frozen smoothed FP kernel on every step. Only the log scale trains."""

    def __init__(self, fp_op, smooth, initial_scale):
        super().__init__()
        device = fp_op.weight.device
        self.register_buffer(
            "reference",
            smoothed_weight(
                fp_op, smooth.detach().to(device).float() if smooth is not None else None
            ),
        )
        self.register_buffer("initial_scale", initial_scale.detach().to(device).float())
        self.log_multiplier = nn.Parameter(torch.zeros_like(self.initial_scale))

    def _encode(self, learn):
        scale = self.initial_scale * self.log_multiplier.exp()
        values = self.reference / scale[:, None, None, None]
        codes = (round_ste(values) if learn else values.round()).clamp(-7, 7)
        return codes, scale

    def forward(self):
        codes, scale = self._encode(learn=True)
        return codes * scale[:, None, None, None]

    @torch.no_grad()
    def pack(self):
        codes, scale = self._encode(learn=False)
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("Invalid learned W4 scale")
        return {"weight_codes": codes.to(torch.int8), "weight_scale": scale}


def a4(values, step, zero, *, learn=False):
    """Quantize/dequantize to unsigned 4-bit codes; use STE only during fitting."""
    rounding = round_ste if learn else torch.round
    zero = zero.detach().float().round().clamp(0, 15)
    codes = (rounding(values / step) + zero).clamp(0, 15)
    return (codes - zero) * step


def patch_outputs(patches, weight, bias, groups):
    """Compute convolution only at cached output sites."""
    if groups == 1:
        return F.linear(patches.flatten(1), weight.flatten(1), bias)
    rows = patches.reshape(len(patches), groups, -1).transpose(0, 1)
    kernels = weight.reshape(groups, weight.shape[0] // groups, -1)
    result = torch.bmm(rows, kernels.transpose(1, 2)).transpose(0, 1).reshape(len(patches), -1)
    return result if bias is None else result + bias


@torch.no_grad()
def reconstruction_mse(rows, targets, weight, bias, groups, step, zero, batch, smooth):
    """Score A4 when affine parameters exist, otherwise score an FP16 input."""
    error = weight.new_zeros(())
    for x, y in zip(rows.split(batch), targets.split(batch)):
        scaled = x.to(weight.device)
        if smooth is not None:
            scaled = scaled / smooth[:, None]
        inputs = scaled.half().float() if step is None else a4(scaled, step, zero)
        pred = patch_outputs(inputs, weight, bias, groups)
        error += (pred - y.to(weight.device)).square().sum()
    return float(error / targets.numel())


def calibrate_layer(
    op, bank, *, alphas, steps, batch, lr, seed, activation_bits=4, smoothing_enabled=True
):
    if activation_bits not in (4, 16):
        raise ValueError(f"Unsupported activation precision: {activation_bits}")
    device = op.weight.device
    patches, targets = bank.training_pairs()
    # Uncapped runs stream CPU patches to the GPU one minibatch at a time.
    if bank.capacity:
        patches, targets = patches.to(device), targets.to(device)
    if not torch.isfinite(targets).all() or not torch.isfinite(patches).all():
        raise ValueError("Nonfinite calibration patches or FP targets")
    bias = None if op.bias is None else op.bias.detach().float()
    input_max = torch.maximum(bank.low.abs(), bank.high.abs())

    # Score smoothing candidates at the activation precision used by this layer.
    best_error = math.inf
    with torch.no_grad():
        for alpha in alphas if smoothing_enabled else (None,):
            scale = smooth_scale(op, input_max, alpha) if smoothing_enabled else None
            codes, w_step = w4_parameters(op, scale)
            step, zero = (
                activation_parameters(bank.low, bank.high, scale)
                if activation_bits == 4
                else (None, None)
            )
            error = reconstruction_mse(
                patches,
                targets,
                codes.float() * w_step[:, None, None, None],
                bias,
                op.groups,
                step,
                zero,
                batch,
                scale,
            )
            if error < best_error:
                best_error = error
                best = alpha, scale, codes, w_step, step, zero
    if not math.isfinite(best_error):
        raise ValueError("No finite smoothing candidate")
    alpha, scale, codes, w_step, initial_step, initial_zero = best
    state = {
        "activation_bits": activation_bits,
        "smoothing_enabled": smoothing_enabled,
        "weight_codes": codes.cpu(),
        "weight_scale": w_step.cpu(),
        "smooth": scale.cpu() if smoothing_enabled else torch.ones_like(input_max, device="cpu"),
    }
    report = {
        "precision": f"W4A{activation_bits}",
        "alpha": alpha,
        "smoothing_enabled": smoothing_enabled,
        "selected_sites": bank.count,
        "cached_sites": len(targets),
        "initial_mse": best_error,
    }
    w4 = LearnableW4(op, scale, w_step)
    log_step = nn.Parameter(initial_step.log().clone()) if activation_bits == 4 else None
    zero = initial_zero
    params = [w4.log_multiplier] + ([] if log_step is None else [log_step])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    generator = torch.Generator(device=patches.device).manual_seed(seed)
    for _ in range(steps):
        if len(targets) <= batch:
            x, y = patches, targets
        else:
            indices = torch.randint(
                len(targets), (batch,), device=patches.device, generator=generator
            )
            x, y = patches[indices], targets[indices]
        x, y = x.to(device), y.to(device)
        if smoothing_enabled:
            x = x / scale[:, None]
        optimizer.zero_grad(set_to_none=True)
        inputs = x.half().float() if log_step is None else a4(x, log_step.exp(), zero, learn=True)
        pred = patch_outputs(inputs, w4(), bias, op.groups)
        F.mse_loss(pred, y).backward()
        optimizer.step()
        with torch.no_grad():
            w4.log_multiplier.clamp_(-12.0, 12.0)
            if log_step is not None:
                log_step.clamp_(math.log(1e-8), math.log(1e8))
    step = log_step.detach().exp() if log_step is not None else None
    packed = w4.pack()
    weight = packed["weight_codes"].float() * packed["weight_scale"][:, None, None, None]
    final_error = reconstruction_mse(
        patches, targets, weight, bias, op.groups, step, zero, batch, scale
    )
    if not math.isfinite(final_error):
        raise ValueError("Nonfinite layer reconstruction after AdamW")
    state.update({key: value.cpu() for key, value in packed.items()})
    report.update(
        {
            "final_mse": final_error,
            "adamw_steps": steps,
            "weight_scale_channels": w_step.numel(),
            "weight_codes_changed": int((packed["weight_codes"] != codes).sum()),
        }
    )
    if step is not None:
        state.update(activation_scale=step.cpu(), zero_point=zero.to(torch.int32).cpu())
        report.update(
            initial_scale=float(initial_step),
            final_scale=float(step),
            initial_zero=int(initial_zero),
            final_zero=int(zero),
        )
    return state, report


class FP16Layer(nn.Module):
    """Run an original Conv2d or Linear with FP16 weights and inputs at evaluation."""

    def __init__(self, op):
        super().__init__()
        if not isinstance(op, (nn.Conv2d, nn.Linear)):
            raise TypeError("FP16 boundary layers must be Conv2d or Linear")
        self.op = op.half()

    def forward(self, inputs):
        x = inputs.to(torch.float16)
        if x.is_cuda:
            with torch.autocast(device_type="cuda", enabled=False):
                return self.op(x)
        # Some CPU builds lack FP16 convolution. Emulate boundary rounding for smoke tests.
        weight = self.op.weight.float()
        bias = self.op.bias.float() if self.op.bias is not None else None
        if isinstance(self.op, nn.Conv2d):
            output = self.op._conv_forward(x.float(), weight, bias)
        else:
            output = F.linear(x.float(), weight, bias)
        return output.half().to(inputs.dtype)


class SmoothedW4Conv(nn.Module):
    """Restore a convolution's smoothed W4 weights and input-channel multipliers."""

    def __init__(self, op, state):
        super().__init__()
        self.op = op
        device = op.weight.device
        weight = state["weight_codes"].float() * state["weight_scale"][:, None, None, None]
        with torch.no_grad():
            op.weight.copy_(weight.to(op.weight))
        self.register_buffer("smooth", state["smooth"].to(device))
        self.input_smoothing_disabled = disabled_input(state)

    def smoothed_input(self, inputs):
        if getattr(self, "input_smooth_folded", False):
            return inputs
        if getattr(self, "input_smoothing_disabled", False):
            return inputs.float()
        return inputs.float() / self.smooth.float().reshape(1, -1, 1, 1)


class W4A16Conv(SmoothedW4Conv):
    """Feed FP16 activations directly to the decoded W4 convolution."""

    def forward(self, inputs):
        scaled = self.smoothed_input(inputs).half()
        if scaled.is_cuda:
            # MMCV or direct calls can supply FP32 parameters. Autocast runs this Conv in FP16.
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                return self.op(scaled)
        # CPU smoke tests can use FP32 convolution on values already rounded to FP16.
        return self.op(scaled.to(self.op.weight.dtype))


class W4A4Conv(SmoothedW4Conv):
    """Apply the saved static A4 quantizer and the decoded W4 convolution."""

    def __init__(self, op, state):
        super().__init__(op, state)
        for key in ("activation_scale", "zero_point"):
            self.register_buffer(key, state[key].to(op.weight.device, copy=True))

    def forward(self, inputs):
        scaled = self.smoothed_input(inputs)
        quantized = a4(scaled, self.activation_scale.float(), self.zero_point.float())
        return self.op(quantized.to(inputs.dtype))
