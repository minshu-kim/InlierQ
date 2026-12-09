"""Capture asymmetric reconstruction pairs for one residual block or the entire FPN."""

from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from Detector2D import detector_common as detector
from Detector2D.w4a4.selection import select_maps


def map_tensors(value, fn):
    if torch.is_tensor(value):
        return fn(value)
    if isinstance(value, (tuple, list)):
        return type(value)(map_tensors(item, fn) for item in value)
    raise TypeError(f"Unexpected block tensor container: {type(value).__name__}")


def cuda_amp(device):
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()


def output_levels(output):
    levels = (output,) if torch.is_tensor(output) else tuple(output)
    if not levels or any(level.ndim != 4 or level.shape[0] != 1 for level in levels):
        raise ValueError("Expected one image and NCHW feature maps at the block output")
    return levels


@torch.enable_grad()
def teacher_targets(teacher, block, image, meta, model_name, rule, audit=None):
    """Differentiate task confidence at the block boundary, keeping the FP teacher frozen."""
    leaves = []

    def boundary(module, args, output):
        if leaves:
            raise ValueError("Expected exactly one call to this block per image")
        for level in output_levels(output):
            leaves.append(level.detach().requires_grad_(True))
        # Protect the tap from downstream in-place operations.
        copies = [leaf.clone() for leaf in leaves]
        return copies[0] if torch.is_tensor(output) else type(output)(copies)

    with block.register_forward_hook(boundary):
        loss = detector.objective(teacher, image.detach(), meta, model_name)
    if not leaves:
        raise ValueError("The FP detector did not execute the selected block")
    grads = torch.autograd.grad(loss, leaves, allow_unused=True)
    targets = []
    if audit is None:
        audit = Counter()
    for index, (level, grad) in enumerate(zip(leaves, grads)):
        sites = select_maps(grad, level, rule, audit)[0]
        if not sites.numel():
            continue
        values = level.detach()[0].flatten(1).index_select(1, sites)
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite full-precision reconstruction target")
        targets.append(
            {
                "level": index,
                "shape": list(level.shape),
                "sites": sites.cpu(),
                "values": values.float().cpu(),
            }
        )
    return targets, len(leaves) - len(targets)


@torch.no_grad()
def student_inputs(student, block, image):
    """Run the already quantized prefix only, including previously reconstructed blocks."""

    class AtBlockInput(Exception):
        pass

    def capture(module, args):
        raise AtBlockInput(map_tensors(args, lambda x: x.detach().to("cpu", copy=True)))

    with block.register_forward_pre_hook(capture), cuda_amp(image.device):
        try:
            student.extract_feat(image)
        except AtBlockInput as found:
            return found.args[0]
    raise ValueError("The quantized prefix did not reach the selected block")


class BlockCache:
    """Use host memory or a temporary local directory. Release data after each block."""

    def __init__(self, cache_dir=None):
        self.temporary = None
        self.records = []
        if cache_dir is not None:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            self.temporary = TemporaryDirectory(prefix="detector2d_block_", dir=cache_dir)

    def append(self, args, targets):
        record = (args, targets)
        if self.temporary is not None:
            path = Path(self.temporary.name) / f"{len(self.records)}.pt"
            torch.save(record, path)
            record = path
        self.records.append(record)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        value = self.records[index]
        return (
            torch.load(value, map_location="cpu", weights_only=True)
            if isinstance(value, Path)
            else value
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.records.clear()
        if self.temporary is not None:
            self.temporary.cleanup()


def selected_mse(block, record, device):
    args, targets = record
    with cuda_amp(device):
        levels = output_levels(block(*map_tensors(args, lambda x: x.to(device))))
    losses = []
    for target in targets:
        level = levels[target["level"]]
        if list(level.shape) != target["shape"]:
            raise ValueError("Student and teacher block output shapes differ")
        selected = level[0].flatten(1).index_select(1, target["sites"].to(device))
        losses.append((selected.float() - target["values"].to(device)).square().mean())
    # Equal weight for each observed FPN level; a residual block has one level.
    return torch.stack(losses).mean()
