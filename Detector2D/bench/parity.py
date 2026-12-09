"""Verify eager intermediates and graph detections on paired W4A4 inputs."""

from collections import deque
from contextlib import ExitStack
from unittest.mock import patch
import json
import torch


def compare(a, b):
    if (a.shape != b.shape) or (a.dtype != b.dtype):
        return dict(
            equal=False,
            reference=[str(a.dtype), list(a.shape)],
            fused=[str(b.dtype), list(b.shape)],
        )
    a, b = a.detach().cpu().contiguous(), b.detach().cpu().contiguous()
    different = (
        (a.reshape(-1).view(torch.uint8) != b.reshape(-1).view(torch.uint8))
        .reshape(a.numel(), a.element_size())
        .any(1)
    )
    bad = int(different.sum())
    finite = not a.is_floating_point() or bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    return dict(
        equal=(not bad and finite), different_elements=bad, elements=a.numel(), finite=finite
    )


def flat(x):
    if isinstance(x, (list, tuple)):
        for v in x:
            yield from flat(v)
    elif x is not None:
        yield torch.as_tensor(x)


def heads(net, cache, stack):
    modules = {"fpn": net.neck}
    if hasattr(net, "roi_head"):
        modules.update(rpn=net.rpn_head, roi_bbox=net.roi_head.bbox_head)
    else:
        # Dense-head inference can call forward() directly, bypassing the parent hook.
        modules.update(retina_cls=net.bbox_head.retina_cls, retina_reg=net.bbox_head.retina_reg)
    for name, mod in modules.items():

        def record(_, __, out, name=name):
            cache.setdefault(name, []).extend(t.detach().cpu().clone() for t in flat(out))

        stack.callback(mod.register_forward_hook(record).remove)
    return tuple(modules)


def infer(net, x, meta):
    return net(return_loss=False, rescale=True, img=[x], img_metas=[[dict(meta)]])[0]


@torch.no_grad()
def verify(args, dataset, rows, indices, out):
    from Detector2D.detector_common import prepare_sample
    from Detector2D.native import cutlass_ops
    from Detector2D.native.packed_model import restore
    from Detector2D.native.fused_ops import install
    from mmcv.runner import wrap_fp16_model

    ds, packed = dataset, args.w4a4
    out.mkdir()
    torch.cuda.set_device(0)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    models = []
    for _ in range(2):
        net, norm, sha, details = restore(args, packed, use_chains=True)
        if (
            sha != args.expected_fp_hash
            or details["smooth_fold"]["retained_input_smoothing"]
            or (args.expected_fold is not None and details["smooth_fold"] != args.expected_fold)
        ):
            raise ValueError("Fingerprint, folding or packed chain mismatch")
        wrap_fp16_model(net)
        models.append(net.eval())
    orig, cand = models
    layers = install(cand, details)
    names = [{m: n for n, m in net.named_modules()} for net in models]
    summary = dict(
        passed=False,
        arithmetic="int4",
        source_sha256=args.expected_source_sha,
        packed=str(packed.resolve()),
        gpu=torch.cuda.get_device_name(),
        int4_layers=layers,
        packed_edges=details["packed_edges"],
        fold_report=details["smooth_fold"],
        graph_checked=True,
        image_ids=[],
    )

    def save():
        (out / "summary.json").write_text(json.dumps(summary, indent=2))

    save()
    print(
        f"Checking {len(layers)} fused W4A4 layers and {details['packed_edges']} packed edges. {out}",
        flush=True,
    )
    try:
        with (out / "checks.jsonl").open("w") as log:

            def check(stage, a, b):
                result = compare(a, b)
                log.write(json.dumps(dict(image_id=image_id, stage=stage, **result)) + "\n")
                if not result["equal"]:
                    raise ValueError(f"id={image_id}: {stage} differs: {result}")

            def check_list(stage, aa, bb):
                if len(aa) != len(bb):
                    raise ValueError(f"id={image_id}: {stage} has different output counts")
                for j, (a, b) in enumerate(zip(aa, bb)):
                    check(f"{stage}/{j}", torch.as_tensor(a), torch.as_tensor(b))

            for i, (row, idx) in enumerate(zip(rows, indices)):
                image_id = row["image_id"]
                x, meta = prepare_sample(ds, idx, norm)
                if "shape" in row and list(x.shape) != row["shape"]:
                    raise ValueError(f"Image {image_id}: preprocessing shape mismatch")
                if i == 0:
                    for net in models:
                        infer(
                            net, x, meta
                        )  # Complete the original one-time guarded packed-forward checks.
                queue = deque()
                emitted = []
                visited = set()
                stages = [{}, {}]
                original_run = cutlass_ops.run

                def key(k, op, consumer):
                    return (names[k][op], names[k].get(consumer))

                def record(op, qa, consumer=None):
                    y = original_run(op, qa, consumer)
                    queue.append((key(0, op, consumer), y.detach().cpu().clone()))
                    return y

                def verify(op, consumer, y):
                    k = key(1, op, consumer)
                    if not queue or queue[0][0] != k:
                        raise ValueError(f"Unexpected fused call {k}")
                    _, expected = queue.popleft()
                    check(f"{k[0]} -> {k[1] or 'fp16'}", expected, y)
                    visited.add(k[0])
                    if consumer is not None:
                        emitted.append(k)

                with ExitStack() as stack:
                    stage_names = heads(orig, stages[0], stack)
                    stack.enter_context(patch.object(cutlass_ops, "run", record))
                    a = infer(orig, x, meta)
                with ExitStack() as stack:
                    heads(cand, stages[1], stack)

                    def forbidden(*args, **kwargs):
                        raise RuntimeError(
                            "Standalone A4 pack or CUTLASS path called by fused W4A4 layer"
                        )

                    stack.enter_context(patch.object(cutlass_ops, "run", forbidden))
                    for n in layers:
                        op = cand.get_submodule(n)
                        stack.enter_context(patch.object(op, "_fusion_observer", verify))
                        stack.enter_context(patch.object(op, "pack_activation", forbidden))
                    b = infer(cand, x, meta)
                if queue or visited != set(layers) or len(set(emitted)) != details["packed_edges"]:
                    raise ValueError(
                        f"Incomplete coverage: missing={set(layers) - visited}, edges={len(set(emitted))}"
                    )
                for stage in stage_names:
                    for model_name, cache in zip(("reference", "fused"), stages):
                        if not cache.get(stage):
                            raise ValueError(
                                f"id={image_id}: no {stage} outputs captured on {model_name}"
                            )
                    check_list(stage, stages[0][stage], stages[1][stage])
                check_list("post_nms_boxes_and_scores_by_class", a, b)
                summary["image_ids"].append(image_id)
                log.flush()
                print(f"{i + 1}/{len(rows)} id={image_id}: eager bitwise PASS", flush=True)
            from Detector2D.feature_graph import FeatureGraphs

            graphs = [
                FeatureGraphs(net, capacity=1, parity="bounded", log_path=out / f"graph_{j}.jsonl")
                for j, net in enumerate(models)
            ]
            for row, idx in zip(rows, indices):
                image_id = row["image_id"]
                x, meta = prepare_sample(ds, idx, norm)
                pair = []
                for net, g in zip(models, graphs):
                    g.prepare(net, x, dict(meta))
                    before = g.replays
                    pair.append(infer(net, x, meta))
                    if g.replays != before + 1:
                        raise RuntimeError("Expected exactly one feature graph replay")
                check_list("graph_post_nms_by_class", *pair)
                print(f"id={image_id}: graph bitwise PASS", flush=True)
        summary["passed"] = True
    except Exception as exc:
        summary["error"] = str(exc)
        raise
    finally:
        save()
    print("PASS:", out / "summary.json")
