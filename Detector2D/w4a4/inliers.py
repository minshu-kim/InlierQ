"""Select output sites and retain the input patches that produced them."""

from collections import Counter

import torch

from Detector2D.w4a4.selection import select_maps


def input_patches(op, image, sites, output_width):
    """Gather receptive fields in Conv2d weight order, including zero padding."""
    channels, height, width = image.shape
    kh, kw = op.kernel_size
    row = (sites // output_width) * op.stride[0] - op.padding[0]
    col = (sites % output_width) * op.stride[1] - op.padding[1]
    y = row[:, None] + torch.arange(kh, device=image.device) * op.dilation[0]
    x = col[:, None] + torch.arange(kw, device=image.device) * op.dilation[1]
    valid = ((y >= 0) & (y < height))[:, :, None] & ((x >= 0) & (x < width))[:, None, :]
    patch = image.permute(1, 2, 0)[
        y.clamp(0, height - 1)[:, :, None], x.clamp(0, width - 1)[:, None, :]
    ]
    return (
        patch.masked_fill(~valid[..., None], 0).permute(0, 3, 1, 2).reshape(-1, channels, kh * kw)
    )


class InlierBank:
    """Keep exact inlier ranges and a bounded, uniform sample of patch/target pairs."""

    def __init__(self, op, capacity, seed):
        if op.padding_mode != "zeros" or isinstance(op.padding, str):
            raise ValueError("Calibration requires Conv2d with numeric zero padding")
        self.op = op
        self.capacity = capacity
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.keys = torch.empty(0, dtype=torch.float64)
        self.patches = self.targets = None
        self.full_patches = []
        self.full_targets = []
        self.low = self.high = None
        self.count = 0
        self.audit = Counter()

    @torch.no_grad()
    def add(self, inputs, outputs, gradient, rule):
        sites = select_maps(gradient, outputs, rule, self.audit)
        for image, target, indices in zip(inputs.detach(), outputs.detach(), sites):
            if indices.numel():
                self._add_image(image, target, indices)

    def training_pairs(self):
        if self.capacity:
            return self.patches, self.targets
        return torch.cat(self.full_patches), torch.cat(self.full_targets)

    def _reservoir_indices(self, count):
        # The lowest random keys form a uniform reservoir over every inlier seen.
        keys = torch.cat(
            (self.keys, torch.rand(count, generator=self.generator, dtype=torch.float64))
        )
        retained = keys.topk(min(self.capacity, len(keys)), largest=False).indices.sort().values
        old = retained[retained < len(self.keys)]
        new = retained[retained >= len(self.keys)] - len(self.keys)
        self.keys = keys[retained]
        return old, new

    def _add_image(self, image, target, sites):
        count = len(sites)
        self.count += count
        if self.capacity:
            old, new = self._reservoir_indices(count)
            patches = [] if self.patches is None else [self.patches[old]]
            targets = [] if self.targets is None else [self.targets[old]]

        for start in range(0, count, 256):
            chunk = sites[start : start + 256]
            rows = input_patches(self.op, image, chunk, target.shape[-1]).float()
            low, high = rows.amin((0, 2)), rows.amax((0, 2))
            self.low = low if self.low is None else torch.minimum(self.low, low)
            self.high = high if self.high is None else torch.maximum(self.high, high)
            if not self.capacity:
                self.full_patches.append(rows.cpu())
                self.full_targets.append(target.flatten(1)[:, chunk].T.float().cpu())
                continue
            offset = new[(new >= start) & (new < start + len(chunk))] - start
            if len(offset):
                offset = offset.to(chunk.device)
                patches.append(rows[offset].cpu())
                targets.append(target.flatten(1)[:, chunk[offset]].T.float().cpu())
        if self.capacity:
            self.patches = torch.cat(patches)
            self.targets = torch.cat(targets)
