"""Compile an existing calibrated checkpoint into the deployable W4A4 artifact."""

import argparse
import os
from pathlib import Path
from Detector2D.native.packed_model import export


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input", type=Path, required=True, help="Calibration run directory or quantized.pt"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mmdet-root", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--model", default="faster_rcnn", choices=("faster_rcnn", "retinanet"))
    args = p.parse_args()
    os.environ.setdefault("TORCH_HOME", str(Path.cwd() / "model_cache"))
    state = args.input / "quantized.pt" if args.input.is_dir() else args.input
    export(args, state, args.output)


if __name__ == "__main__":
    main()
