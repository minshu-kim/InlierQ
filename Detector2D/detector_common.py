"""Shared COCO and MMDetection adapters for the 2D detector examples."""

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

MODELS = {
    "faster_rcnn": (
        "faster_rcnn/faster_rcnn_r50_fpn_1x_coco.py",
        "https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth",
    ),
    "retinanet": (
        "regnet/retinanet_regnetx-3.2GF_fpn_1x_coco.py",
        "https://download.openmmlab.com/mmdetection/v2.0/regnet/retinanet_regnetx-3.2GF_fpn_1x_coco/retinanet_regnetx-3.2GF_fpn_1x_coco_20200520_163141-cb1509e8.pth",
    ),
}


def objective(model, img, meta, kind):
    """Compute the mean negative log probability of the top detections per class."""
    from mmdet.core import bbox2roi

    features = model.extract_feat(img)
    if kind == "retinanet":
        scores, _ = model.bbox_head(features)
        logits = torch.cat([level.permute(0, 2, 3, 1).reshape(-1, 80) for level in scores])
        probabilities = logits.sigmoid()
    else:
        # Proposals are fixed while ROI scores backpropagate to the feature maps.
        with torch.no_grad():
            cls, reg = model.rpn_head(features)
            proposals = model.rpn_head.get_bboxes(
                cls, reg, img_metas=[meta], cfg=model.test_cfg.rpn
            )
        rois = bbox2roi(proposals)
        logits = model.roi_head._bbox_forward(features, rois)["cls_score"]
        if not len(logits):
            raise RuntimeError("No FP proposals")
        probabilities = logits.softmax(-1)[:, :80]  # Exclude the background class.
    top_scores = probabilities.topk(min(500, len(probabilities)), dim=0).values
    return -top_scores.clamp_min(1e-8).log().mean()


def matching_indices(ids, reference, model_name, fp_hash):
    if reference["model"] != model_name or reference["fp_state_sha256"] != fp_hash:
        raise ValueError("Reference model or FP checkpoint differs from the calibration model")
    wanted = reference["image_ids"]
    if not wanted or len(set(wanted)) != len(wanted):
        raise ValueError("Reference image IDs must be nonempty and unique")
    positions = {image_id: i for i, image_id in enumerate(ids)}
    try:
        return [positions[image_id] for image_id in wanted]
    except KeyError as exc:
        raise ValueError(f"COCO train2017 is missing reference image ID {exc.args[0]}") from exc


def calibration_indices(dataset, args, fingerprint):
    """Replay saved image IDs or sample without replacement from COCO train2017."""
    if args.reference_settings:
        reference = json.loads(args.reference_settings.read_text(encoding="utf-8"))
        return matching_indices(dataset.ids, reference, args.model, fingerprint)
    if not 0 < args.samples <= len(dataset):
        raise ValueError(
            f"Requested {args.samples} calibration images from a dataset of {len(dataset)}"
        )
    return random.Random(args.seed).sample(range(len(dataset)), args.samples)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def detector_config(model_name, checkout=None):
    """Resolve the official config from the installed package or an external checkout."""
    import mmdet

    checkout = checkout or os.environ.get("MMDET_ROOT")
    configs = (
        Path(checkout).expanduser() / "configs"
        if checkout
        else Path(mmdet.__file__).resolve().parent / ".mim" / "configs"
    )
    path = configs / MODELS[model_name][0]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Set MMDET_ROOT to a v2.28.2 checkout.")
    return path


def load_detector(args, device="cuda:0"):
    """Load and fuse the FP detector used as the reference for all phases."""
    import mmcv
    import mmdet
    from mmcv.cnn import fuse_conv_bn
    from mmdet.apis import init_detector

    if not mmdet.__version__.startswith("2.28."):
        raise RuntimeError("Use MMDetection 2.28.x, not 3.x")
    _, checkpoint_url = MODELS[args.model]
    config = mmcv.Config.fromfile(str(detector_config(args.model, args.mmdet_root)))
    checkpoint = str(args.checkpoint) if args.checkpoint else checkpoint_url
    model = init_detector(config, checkpoint, device=device).eval()
    model = fuse_conv_bn(model)
    model.requires_grad_(False)

    # Hash after BN folding so calibration and evaluation compare the effective FP weights.
    fingerprint = hashlib.sha256()
    for name, value in model.state_dict().items():
        fingerprint.update(name.encode())
        fingerprint.update(value.detach().cpu().contiguous().numpy().tobytes())
    return model, config.img_norm_cfg, fingerprint.hexdigest()


def prepare_sample(dataset, index, norm, *, grad=False):
    """Apply the detector's resize, normalization and padding to one COCO image."""
    import mmcv

    image, _ = dataset[index]
    # CocoDetection provides RGB PIL images. MMCV's normalization expects BGR input.
    bgr = np.asarray(image)[:, :, ::-1].copy()
    resized, _ = mmcv.imrescale(bgr, (1333, 800), return_scale=True)
    height, width = resized.shape[:2]
    original_height, original_width = bgr.shape[:2]
    width_scale = width / original_width
    height_scale = height / original_height
    normalized = mmcv.imnormalize(
        resized.astype(np.float32), np.array(norm["mean"]), np.array(norm["std"]), norm["to_rgb"]
    )
    padded = mmcv.impad_to_multiple(normalized, 32)
    meta = {
        "ori_shape": bgr.shape,
        "img_shape": resized.shape,
        "pad_shape": padded.shape,
        "scale_factor": np.array(
            [width_scale, height_scale, width_scale, height_scale], dtype=np.float32
        ),
        "flip": False,
        "img_norm_cfg": norm,
    }
    tensor = torch.from_numpy(padded.transpose(2, 0, 1)).unsqueeze(0).cuda()
    return tensor.requires_grad_(grad), meta


def coco_scores(model, dataset, norm, limit=None):
    """Return COCO bbox scores in percent, or None after a limited smoke run."""
    predictions = []
    category_ids = dataset.coco.getCatIds()
    num_images = min(len(dataset), limit) if limit else len(dataset)
    for index in range(num_images):
        image, meta = prepare_sample(dataset, index, norm)
        with torch.no_grad():
            detections = model(return_loss=False, rescale=True, img=[image], img_metas=[[meta]])[0]
        for class_index, boxes in enumerate(detections):
            for box in boxes:
                x1, y1, x2, y2, score = map(float, box)
                predictions.append(
                    {
                        "image_id": dataset.ids[index],
                        "category_id": category_ids[class_index],
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": score,
                    }
                )
        if (index + 1) % 100 == 0:
            print("eval", index + 1, "/", len(dataset), flush=True)

    if limit:
        print("Smoke completed; AP intentionally not reported")
        return
    if not predictions:
        raise RuntimeError("No detections")
    from pycocotools.cocoeval import COCOeval

    evaluator = COCOeval(dataset.coco, dataset.coco.loadRes(predictions), "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {key: float(evaluator.stats[i]) * 100 for i, key in enumerate(("AP", "AP50", "AP75"))}
