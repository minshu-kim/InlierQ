"""Inlier-guided AWQ with exact patch Gram error on selected output sites."""

import math

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_GROUP_SIZE = 64
DEFAULT_INLIER_RATIO = 0.05


def search_grids(alpha_steps=None, clip_steps=None, device="cpu"):
    """Build AWQ candidates, or the inclusive grids requested by explicit step counts."""
    # llm-awq uses range(n_grid) and range(int(max_shrink * n_grid)).
    n_grid = 20
    if alpha_steps is None:
        alpha = torch.tensor(
            [i / n_grid for i in range(n_grid)], dtype=torch.float32, device=device
        )
    else:
        alpha = torch.linspace(0, 1, alpha_steps + 1, device=device)
    if clip_steps is None:
        clip = torch.tensor(
            [1 - i / n_grid for i in range(int(0.5 * n_grid))], dtype=torch.float32, device=device
        )
    else:
        clip = torch.linspace(1, 0.5, clip_steps, device=device)
    return {"alpha": alpha, "clip": clip}


def affine(w, ratio=1.0, size=DEFAULT_GROUP_SIZE):
    """Quantize and dequantize each output channel in groups of up to size weights."""
    flat = w.reshape(w.shape[0], -1)
    padding = -flat.shape[1] % size
    groups = F.pad(flat, (0, padding)).reshape(flat.shape[0], -1, size)

    # Include zero in every group's range, including the padded final group.
    zeros = torch.zeros_like(groups[..., 0])
    lower = torch.minimum(groups.amin(-1), zeros) * ratio
    upper = torch.maximum(groups.amax(-1), zeros) * ratio
    step = ((upper - lower) / 15).clamp_min(1e-8)
    zero_point = (-lower / step).round().clamp(0, 15)

    codes = (groups / step[..., None] + zero_point[..., None]).round().clamp(0, 15)
    dequantized = (codes - zero_point[..., None]) * step[..., None]
    return dequantized.flatten(1)[:, : flat.shape[1]].reshape_as(w)


class AWQConv(nn.Module):
    """Apply the inverse channel scale before convolution with dequantized weights."""

    def __init__(self, op, weight, scale):
        super().__init__()
        self.op = op
        self.register_buffer("scale", scale)
        with torch.no_grad():
            self.op.weight.copy_(weight)

    def forward(self, x):
        # Stored weights are Q/DQ floats; Conv is FP16 at inference.
        return self.op(x / self.scale.to(x).reshape(1, -1, 1, 1))


class InlierPatchStatistics:
    """Accumulate input magnitudes and patch Gram matrices for one convolution."""

    def __init__(self, op):
        self.op = op
        self.count = 0
        self.gram = None
        self.total = None

    @torch.no_grad()
    def add(self, inputs, outputs, gradient, keep):
        """Select output sites by the channel L1 norm of their task gradients."""
        if gradient is None or not torch.isfinite(gradient).all():
            raise RuntimeError("Missing/nonfinite task gradient")
        score = gradient.float().abs().sum(1).flatten(1)
        if score.max() == 0:
            raise RuntimeError("All-zero saliency: cannot define a meaningful inlier set")
        count = max(1, math.ceil(keep * score.shape[1]))
        indices = torch.argsort(score, dim=1, descending=True, stable=True)[:, :count]
        self._accumulate(inputs, outputs, indices)

    def _accumulate(self, x, y, indices):
        op = self.op
        batch_size, _, height, width = y.shape
        # Unfold orders input patches in the same spatial order as the output sites.
        patches = F.unfold(
            x.float(), op.kernel_size, dilation=op.dilation, padding=op.padding, stride=op.stride
        )
        if patches.shape[-1] != height * width:
            raise RuntimeError("Patch/output alignment mismatch")
        kernel_area = math.prod(op.kernel_size)
        patch_width = (op.in_channels // op.groups) * kernel_area
        if self.gram is None:
            self.gram = torch.zeros(op.groups, patch_width, patch_width, device=x.device)
            self.total = torch.zeros(op.in_channels, device=x.device)
        count = indices.shape[1]
        for b in range(batch_size):
            for start in range(0, count, 512):
                chunk = slice(start, min(start + 512, count))
                sites = indices[b, chunk]
                # Each convolution group has its own Gram matrix over flattened patches.
                rows = patches[b][:, sites].T.reshape(-1, op.groups, patch_width).permute(1, 0, 2)
                self.gram += rows.transpose(1, 2) @ rows
                channel_patches = rows.permute(1, 0, 2).reshape(-1, op.in_channels, kernel_area)
                self.total += channel_patches.abs().sum((0, 2)) / kernel_area
            self.count += count

    def error(self, delta):
        """Return per-output-channel MSE for a weight change on the collected sites."""
        op = self.op
        grouped_delta = delta.reshape(op.groups, op.out_channels // op.groups, -1)
        projected = grouped_delta @ (self.gram / self.count)
        return (projected * grouped_delta).sum(-1).reshape(-1)

    def _expand_scale(self, scale, weight):
        op = self.op
        grouped = scale.reshape(op.groups, 1, op.in_channels // op.groups, 1, 1)
        return grouped.expand(
            op.groups, op.out_channels // op.groups, -1, *op.kernel_size
        ).reshape_as(weight)

    def _search_scale(self, weight, alphas, group_size):
        """Choose one alpha for the layer before searching group clipping ratios."""
        mean_magnitude = (self.total / self.count).clamp_min(1e-8)
        best_error = None
        for alpha in alphas:
            scale = mean_magnitude.pow(alpha)
            scale = (scale / (scale.min() * scale.max()).sqrt()).clamp(1e-4, 1e4)
            expanded_scale = self._expand_scale(scale, weight)
            scaled_weight = weight * expanded_scale
            delta = (affine(scaled_weight, size=group_size) - scaled_weight) / expanded_scale
            error = self.error(delta).mean()
            if best_error is None or error < best_error:
                best_error = error
                best_scale = scale.clone()
                best_alpha = float(alpha)
        return best_scale, best_alpha

    def _search_clipping(self, scaled_weight, expanded_scale, clip_grid, group_size):
        """Keep the best ratio for each output channel while sweeping one group at a time."""
        num_groups = math.ceil(scaled_weight[0].numel() / group_size)
        ratios = torch.ones(self.op.out_channels, num_groups, device=scaled_weight.device)

        def output_error(candidate):
            quantized = affine(scaled_weight, candidate, group_size)
            return self.error((quantized - scaled_weight) / expanded_scale)

        best_error = output_error(ratios)
        for group in range(num_groups):
            for ratio in clip_grid:
                candidate = ratios.clone()
                candidate[:, group] = ratio
                error = output_error(candidate)
                ratios[:, group] = torch.where(error < best_error, ratio, ratios[:, group])
                best_error = torch.minimum(best_error, error)
        return ratios, best_error

    @torch.no_grad()
    def search(self, alpha_steps=None, clip_steps=None, group_size=DEFAULT_GROUP_SIZE):
        if group_size < 1:
            raise ValueError("Weight group size must be positive")
        weight = self.op.weight.detach().float()
        grids = search_grids(alpha_steps, clip_steps, device=weight.device)
        scale, alpha = self._search_scale(weight, grids["alpha"], group_size)
        expanded_scale = self._expand_scale(scale, weight)
        scaled_weight = weight * expanded_scale
        ratios, error = self._search_clipping(
            scaled_weight, expanded_scale, grids["clip"], group_size
        )
        report = {
            "alpha": alpha,
            "selected_rows": self.count,
            "mse": float(error.mean()),
            "clip_mean": float(ratios.mean()),
            "group_size": group_size,
        }
        return affine(scaled_weight, ratios, group_size), scale, report
