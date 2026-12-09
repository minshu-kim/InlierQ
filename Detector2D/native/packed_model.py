"""Lower stock ResNet bottlenecks to packed CUDA operations and serialize a deployable state."""

import hashlib
from pathlib import Path
from types import MethodType

import torch
from torch import nn

from Detector2D.native.cutlass_ops import BACKEND
from Detector2D.native.layers import ConvGeometry, TensorCoreConv, install_state, replace
from Detector2D.w4a4.quantization import FP16Layer, W4A16Conv

FORMAT = "inlierq.detector2d.packed_int4.v1"
BUFFERS = ("smooth", "weight_scale", "activation_scale", "packed", "correction", "bias")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def geometry(layer):
    return (layer.shape, layer.stride, layer.padding, layer.dilation, layer.groups)


def eligible(block):
    # Only replace the exact, known inference graph, never a subclass/plugin/DCN.
    return (
        type(block).__module__ == "mmdet.models.backbones.resnet"
        and type(block).__name__ == "Bottleneck"
        and not block.with_plugins
        and isinstance(block.relu, nn.ReLU)
        and all(isinstance(getattr(block, name), nn.Identity) for name in ("norm1", "norm2"))
        and all(
            isinstance(op, TensorCoreConv) and op.groups == 1
            for op in (block.conv1, block.conv2, block.conv3)
        )
        and all(
            a.shape[0] % 32 == 0 and a.shape[0] == b.shape[1]
            for a, b in ((block.conv1, block.conv2), (block.conv2, block.conv3))
        )
    )


def packed_forward(self, x):
    # Match the saved FP16 rounding and both ReLUs inside the producer epilogues.
    a, b, c = self.conv1, self.conv2, self.conv3
    packed = a(x, next_conv=b)
    packed = b.from_packed(packed, c)
    out = self.norm3(c.from_packed(packed))
    residual = x if self.downsample is None else self.downsample(x)
    out += residual
    return self.relu(out)


def guarded_forward(self, x):
    expected = type(self).forward(self, x)
    result = packed_forward(self, x)
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    self.forward = MethodType(packed_forward, self)
    return result


@torch.no_grad()
def build(model, checkpoint, model_name, fp_hash, source_hash):
    details = install_state(model, "w4a4", checkpoint, model_name, fp_hash)
    return {
        "format": FORMAT,
        "model": model_name,
        "fp_state_sha256": fp_hash,
        "source_sha256": source_hash,
        "details": details,
        "program": [n for n, m in model.named_modules() if eligible(m)],
        "spec": {
            n: (geometry(model.get_submodule(n)), model.get_submodule(n).zero)
            for n in details["int4_mma_layers"]
        },
        "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }


@torch.no_grad()
def install_packed(model, artifact, model_name, fp_hash, use_chains):
    if (artifact["format"], artifact["model"], artifact["fp_state_sha256"]) != (
        FORMAT,
        model_name,
        fp_hash,
    ):
        raise ValueError("Packed artifact and base detector identity differ")
    state, details = artifact["state"], artifact["details"]
    if set(artifact["spec"]) != set(details["int4_mma_layers"]):
        raise ValueError("Incomplete packed INT4 layer coverage")
    for n in details["fp16_endpoints"]:
        replace(model, n, FP16Layer(model.get_submodule(n)))
    for n in details["w4a16_exceptions"]:
        op = model.get_submodule(n)
        wrapper = W4A16Conv.__new__(W4A16Conv)
        nn.Module.__init__(wrapper)
        wrapper.op = op
        wrapper.register_buffer("smooth", state[n + ".smooth"])
        replace(model, n, wrapper)
    for n, (spec, zero) in artifact["spec"].items():
        op = model.get_submodule(n)
        wrapper = TensorCoreConv.__new__(TensorCoreConv)
        ConvGeometry.__init__(wrapper, op)
        if geometry(wrapper) != spec or not 0 <= zero <= 15:
            raise ValueError(f"Invalid packed layer geometry at {n}")
        wrapper.zero = zero
        for key in BUFFERS:
            wrapper.register_buffer(key, state[n + "." + key])
        oc, cg, kh, kw = wrapper.shape
        if (
            wrapper.packed.dtype != torch.int32
            or not wrapper.packed.is_contiguous()
            or tuple(wrapper.packed.shape) != (oc, kh, kw, (cg + 31) // 32 * 4)
        ):
            raise ValueError(f"Invalid packed words at {n}")
        wrapper.prepare_cutlass_filter()
        replace(model, n, wrapper)
    model.load_state_dict(state, strict=True)
    disabled = set(details.get("smoothing_disabled_layers", []))
    if not disabled.issubset(set(details["int4_mma_layers"]) | set(details["w4a16_exceptions"])):
        raise ValueError("Unknown disabled smoothing layer in packed artifact")
    for n in disabled:
        op = model.get_submodule(n)
        if not torch.equal(op.smooth, torch.ones_like(op.smooth)):
            raise ValueError(f"Non-unit disabled smoothing at {n}")
        op.input_smoothing_disabled = True
    names = [n for n, m in model.named_modules() if eligible(m)]
    if names != artifact["program"]:
        raise ValueError("Compiled program no longer matches the installed detector")
    if use_chains:
        for n in names:
            block = model.get_submodule(n)
            block.forward = MethodType(guarded_forward, block)
    return {
        **details,
        "eval_path": BACKEND,
        "weight_loading": "offline packed INT4",
        "packed_chains": names if use_chains else [],
        "packed_edges": 2 * len(names) if use_chains else 0,
        "source_sha256": artifact["source_sha256"],
    }


def export(args, checkpoint, path):
    from Detector2D import detector_common as detector

    path = path.expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"Choose a new deployment file: {path}")
    model, _, fp_hash = detector.load_detector(args)
    model.cpu()
    artifact = build(
        model,
        torch.load(checkpoint, map_location="cpu", weights_only=True),
        args.model,
        fp_hash,
        digest(checkpoint),
    )
    artifact["classes"] = tuple(model.CLASSES)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        try:
            torch.save(artifact, f)
        except BaseException:
            f.close()
            path.unlink()
            raise
    n = len(artifact["program"])
    print(
        f"Compiled {len(artifact['spec'])} INT4 convolutions; {n} packed bottlenecks "
        f"({2 * n} packed activation edges). Saved {path}"
    )


def restore(args, path, use_chains):
    import mmcv
    import mmdet
    from mmcv.cnn import fuse_conv_bn
    from mmdet.apis import init_detector
    from Detector2D.detector_common import detector_config

    if not mmdet.__version__.startswith("2.28."):
        raise RuntimeError("Use MMDetection 2.28.x")
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    fingerprint = artifact["fp_state_sha256"]
    if getattr(args, "expected_source_sha", artifact["source_sha256"]) != artifact["source_sha256"]:
        raise ValueError("The replay refers to a different calibration checkpoint")
    config = mmcv.Config.fromfile(str(detector_config(args.model, args.mmdet_root)))
    # Only allocate the FP skeleton on CPU. No original W4 / FP checkpoint is loaded here.
    model = fuse_conv_bn(init_detector(config, None, device="cpu").eval())
    details = install_packed(model, artifact, args.model, fingerprint, use_chains)
    if getattr(args, "fold_smooth", False):
        from Detector2D.native.smooth_fold import fold_model

        details["smooth_fold"] = fold_model(model)
    model.CLASSES = artifact["classes"]
    del artifact
    return model.requires_grad_(False).cuda().eval(), config.img_norm_cfg, fingerprint, details
