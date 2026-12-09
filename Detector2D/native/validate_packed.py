"""Evaluate the same packed detector and precision policy with or without folding."""

import argparse
import json
import os
from pathlib import Path

from Detector2D import detector_common as detector


def main():
    from mmcv.runner import wrap_fp16_model
    from torchvision.datasets import CocoDetection
    from Detector2D.native.packed_model import restore
    from Detector2D.native.selftest import verify

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=detector.MODELS, default="faster_rcnn")
    p.add_argument("--packed-model", type=Path, required=True)
    p.add_argument("--mmdet-root", type=Path)
    p.add_argument("--data", type=Path, default=Path(os.getenv("COCO_ROOT", "data/coco")))
    p.add_argument("--fold-smooth", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--output", type=Path, help="Optional new JSON file outside the dataset")
    args = p.parse_args()
    if args.output and (
        args.output.exists() or args.output.resolve().is_relative_to(args.data.resolve())
    ):
        p.error("Choose an unused output path outside the dataset")
    verify("w4a4")
    model, norm, _, details = restore(args, args.packed_model, use_chains=True)
    wrap_fp16_model(model)
    model.eval()
    val = CocoDetection(
        str(args.data / "val2017"), str(args.data / "annotations/instances_val2017.json")
    )
    result = {
        "fold_smooth": args.fold_smooth,
        "source_sha256": details["source_sha256"],
        "fold_report": details.get("smooth_fold"),
        **detector.coco_scores(model, val, norm),
    }
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
