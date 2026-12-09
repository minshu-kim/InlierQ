"""Load and time one deployment per process so allocator and graph pools remain isolated."""

import gc
import json
import random
from statistics import mean
import numpy as np
import torch
from Detector2D import detector_common as detector
from Detector2D.bench.runtime import infer_one, storage_by_dtype
from Detector2D.feature_graph import FeatureGraphs


def load_deployment(args, profile):
    from mmcv.runner import wrap_fp16_model

    if profile.capture_features:
        from Detector2D.native.packed_model import restore

        model, norm, digest, details = restore(args, args.w4a4, use_chains=True)
        if details["smooth_fold"]["retained_input_smoothing"] or (
            args.expected_fold is not None and args.expected_fold != details["smooth_fold"]
        ):
            raise ValueError("W4A4 smoothing policy differs from the expected boundary-off policy.")
        if profile.key == "w4a4":
            from Detector2D.native.fused_ops import install

            details["fused_layers"] = install(model, details)
            details["eval_path"] = "fused INT4 Tensor Core MMA"
    else:
        model, norm, digest = detector.load_detector(args)
        details = {}
        if profile.key == "w4a16":
            from Detector2D.native.layers import install

            details = install(model, "w4a16", args.w4a16, args.model, digest)
    if digest != args.expected_fp_hash:
        raise ValueError("Base detector fingerprint differs across checkpoints.")
    wrap_fp16_model(model)
    return model.eval(), norm, details


@torch.no_grad()
def measure(args, profile, dataset, plan, folder):
    torch.cuda.set_device(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    model, norm, details = load_deployment(args, profile)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    inventory = storage_by_dtype(model)
    graphs = None
    if profile.capture_features:
        graphs = FeatureGraphs(
            model,
            capacity=args.capacity,
            parity=args.parity_policy,
            log_path=folder / (profile.key + "_parity.jsonl"),
        )
    warm, timed = plan
    print(f"[{profile.key}] {len(warm)} warmup, {len(timed)} timed images", flush=True)
    for index in warm:
        infer_one(model, dataset, index, norm, measure=False, graphs=graphs)
    rows = [infer_one(model, dataset, index, norm, measure=True, graphs=graphs) for index in timed]
    result = dict(
        variant=profile.key,
        backend=profile.backend,
        details=details,
        images=rows,
        graph=graphs.report() if graphs else None,
        mean_ms=mean(r["ms"] for r in rows),
        peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in rows),
        model_storage_bytes=sum(inventory.values()),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
    )
    (folder / (profile.key + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False))
