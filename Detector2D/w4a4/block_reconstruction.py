"""Sequential reconstruction of W4 weight scales and optional A4 activation scales."""

import math
import random
import re
from collections import Counter

import torch
from torch import nn

from Detector2D import detector_common as detector
from Detector2D.w4a4.block_data import (
    BlockCache,
    selected_mse,
    student_inputs,
    teacher_targets,
)
from Detector2D.w4a4.quantization import (
    WEIGHT_SCALE_POLICY,
    LearnableW4,
    SmoothedW4Conv,
    W4A4Conv,
    a4,
)
from Detector2D.w4a4.selection import (
    GaussianInliers,
    selection_report,
)


class TrainableConv(nn.Module):
    """Fit quantizer scales against the same FP kernel used during layer calibration."""

    def __init__(self, base, teacher_op, state):
        super().__init__()
        self.base = base
        self.w4 = LearnableW4(
            teacher_op,
            state["smooth"] if state.get("smoothing_enabled", True) else None,
            state["weight_scale"],
        )
        self.log_multiplier = (
            nn.Parameter(torch.zeros_like(base.activation_scale, dtype=torch.float32))
            if isinstance(base, W4A4Conv)
            else None
        )

    def scale(self):
        return self.base.activation_scale.float() * self.log_multiplier.exp()

    def forward(self, inputs):
        x = self.base.smoothed_input(inputs)
        op = self.base.op
        if self.log_multiplier is not None:
            x = a4(x, self.scale(), self.base.zero_point, learn=True).to(inputs.dtype)
        else:
            x = x.half()
            if not x.is_cuda:
                x = x.to(op.weight.dtype)
        return op._conv_forward(x, self.w4().to(op.weight.dtype), op.bias)

    @torch.no_grad()
    def pack(self):
        fields = self.w4.pack()
        if self.log_multiplier is not None:
            fields["activation_scale"] = self.scale()
        return fields


@torch.no_grad()
def install_scales(base, state):
    op = base.op
    weight = state["weight_codes"].float() * state["weight_scale"][:, None, None, None]
    op.weight.copy_(weight.to(op.weight))
    if isinstance(base, W4A4Conv):
        base.activation_scale.copy_(state["activation_scale"])


def block_plan(student):
    """Follow backbone stage order, then optimize the entire multi-output FPN."""
    names = [n for n, _ in student.named_modules() if re.fullmatch(r"backbone\.layer\d+\.\d+", n)]
    names.sort(key=lambda n: tuple(map(int, re.findall(r"\d+", n))))
    names.append("neck")
    all_w4 = {n for n, op in student.named_modules() if isinstance(op, SmoothedW4Conv)}
    result = {block: sorted(n for n in all_w4 if n.startswith(block + ".")) for block in names}
    covered = {n for layers in result.values() for n in layers}
    if not all_w4 or covered != all_w4:
        raise ValueError(
            f"Cannot assign all W4 layers to detector blocks: {sorted(all_w4 - covered)}"
        )
    return result


def replace(model, name, module):
    parent, _, attr = name.rpartition(".")
    setattr(model.get_submodule(parent), attr, module)


@torch.no_grad()
def cache_error(block, cache, device):
    total = torch.zeros((), dtype=torch.float64, device=device)
    for i in range(len(cache)):
        total += selected_mse(block, cache[i], device).double()
    return float(total / len(cache))


def fit_block(student, name, layer_names, cache, *, teacher, states, steps, lr, seed):
    block = student.get_submodule(name)
    device = next(block.parameters()).device
    before = cache_error(block, cache, device)
    if not math.isfinite(before):
        raise ValueError(f"Nonfinite baseline block MSE in {name}")
    wrappers = {
        n: TrainableConv(student.get_submodule(n), teacher.get_submodule(n), states[n])
        for n in layer_names
    }
    for n, wrapper in wrappers.items():
        replace(student, n, wrapper)
    try:
        params = [w.w4.log_multiplier for w in wrappers.values()]
        params += [w.log_multiplier for w in wrappers.values() if w.log_multiplier is not None]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        scaler = torch.cuda.amp.GradScaler(init_scale=128.0) if device.type == "cuda" else None
        rng = random.Random(seed)
        order = []
        inactive = set()
        updates = retries = 0
        while updates < steps:
            if not order:
                order = [i for i in range(len(cache)) if i not in inactive]
                if not order:
                    break
                rng.shuffle(order)
            image_index = order.pop()
            loss = selected_mse(block, cache[image_index], device)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss in {name} at update {updates}")
            # A selected output may bypass all trainable convolutions in this block.
            if not loss.requires_grad:
                inactive.add(image_index)
                continue
            optimizer.zero_grad(set_to_none=True)
            if scaler is None:
                loss.backward()
                optimizer.step()
            else:
                old_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < old_scale:
                    retries += 1
                    if retries > 100:
                        raise ValueError(f"Repeated FP16 gradient overflow in {name}")
                    continue
            with torch.no_grad():
                for wrapper in wrappers.values():
                    wrapper.w4.log_multiplier.clamp_(-12.0, 12.0)
                    if wrapper.log_multiplier is not None:
                        wrapper.log_multiplier.clamp_(-12.0, 12.0)
            updates += 1
            if updates == 1 or updates % 100 == 0 or updates == steps:
                print(
                    f"  {name}: update {updates}/{steps}, image MSE {float(loss.detach()):.6g}",
                    flush=True,
                )
    finally:
        for n, wrapper in wrappers.items():
            replace(student, n, wrapper.base)
    # Check the exported, hard-rounded inference path on every cached calibration image.
    with torch.no_grad():
        proposals = {n: w.pack() for n, w in wrappers.items()}
        accepted = False
        try:
            for n, w in wrappers.items():
                install_scales(w.base, proposals[n])
            candidate = cache_error(block, cache, device)
            accepted = math.isfinite(candidate) and candidate < before
        finally:
            if not accepted:
                for n, w in wrappers.items():
                    install_scales(w.base, states[n])
        if accepted:
            for n, fields in proposals.items():
                states[n].update(
                    {key: value.detach().cpu().clone() for key, value in fields.items()}
                )
    return {
        "initial_mse": before,
        "candidate_mse": candidate if math.isfinite(candidate) else None,
        "retained_mse": candidate if accepted else before,
        "accepted": accepted,
        "adamw_steps": updates,
        "amp_retries": retries,
        "images_without_trainable_path": len(inactive),
    }


def reconstruct(teacher, student, source, dataset, norm, fingerprint, args):
    """The student uses the source checkpoint's selection rule. The teacher stays in FP32."""
    settings = source["settings"].copy()
    indices = detector.matching_indices(dataset.ids, settings, args.model, fingerprint)
    seed = settings["seed"]
    rule = GaussianInliers.from_settings(settings["inlier_selection"])
    plan = block_plan(student)
    states = {n: dict(v) for n, v in source["layers"].items()}
    reports = []
    for index, (name, layers) in enumerate(plan.items()):
        print(f"Block {index + 1}/{len(plan)}: {name} ({len(layers)} W4 layers)", flush=True)
        if not layers:
            reports.append({"block": name, "layers": [], "adamw_steps": 0})
            continue
        audit = Counter()
        used_ids = []
        with BlockCache(args.cache_dir) as cache:
            for pos in indices:
                image, meta = detector.prepare_sample(dataset, pos, norm, grad=False)
                targets, _ = teacher_targets(
                    teacher, teacher.get_submodule(name), image, meta, args.model, rule, audit
                )
                if not targets:
                    continue
                inputs = student_inputs(student, student.get_submodule(name), image)
                cache.append(inputs, targets)
                used_ids.append(dataset.ids[pos])
            if not len(cache):
                raise ValueError(
                    f"No selected sites across calibration images for block {name}: {rule}, {dict(audit)}"
                )
            print(
                f"  cached {len(cache)} images, {audit['selected_sites']}/{audit['total_sites']} selected output sites",
                flush=True,
            )
            fit = fit_block(
                student,
                name,
                layers,
                cache,
                teacher=teacher,
                states=states,
                steps=args.block_steps,
                lr=args.block_lr,
                seed=seed + index,
            )
        reports.append(
            {
                "block": name,
                "layers": layers,
                "image_ids": used_ids,
                "selected_sites": audit["selected_sites"],
                "selection_audit": selection_report(audit),
                **fit,
            }
        )
        detector.write_json(args.output / "block_report.json", reports)
        print(
            f"  {name}: calibration MSE {fit['initial_mse']:.6g} -> {fit['retained_mse']:.6g}",
            flush=True,
        )

    settings["reconstruction"] = {
        "method": "sequential-block",
        "source_run": str(args.source_run.resolve()),
        "block_steps": args.block_steps,
        "lr_log_scale": args.block_lr,
        "zero_point_policy": "fixed_at_source_value",
        "teacher": "FP32 block output",
        "student_input": "quantized upstream prefix",
        "loss": "mean squared error on selected sites; equal level and image weights",
        "inlier_selection": rule.settings(),
        "trainable": "W4 and A4 log scales",
        "weight_scale_policy": WEIGHT_SCALE_POLICY,
        "blocks": list(plan),
    }
    detector.write_json(args.output / "settings.json", settings)
    detector.write_json(args.output / "block_report.json", reports)
    path = args.output / "quantized.pt"
    torch.save(
        {"format": source["format"], "settings": settings, "layers": states},
        path.with_suffix(".tmp"),
    )
    path.with_suffix(".tmp").replace(path)
    print(f"Block reconstruction complete: {path}", flush=True)
