#!/usr/bin/env bash
# Linux x86_64, NVIDIA GPU; run from any directory.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/.." && pwd)
if ! command -v conda >/dev/null; then
  echo "Conda is required. Run this from your server's Conda shell." >&2
  exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda activate inlierq 2>/dev/null; then
  conda create -y -n inlierq python=3.10 pip
  conda activate inlierq
fi
py="$CONDA_PREFIX/bin/python"
"$py" - <<'PY'
import os, sys
from pathlib import Path
if Path(sys.prefix).resolve() != Path(os.environ["CONDA_PREFIX"]).resolve():
    sys.exit("Python prefix does not match the activated inlierq environment.")
if sys.version_info[:2] != (3, 10):
    sys.exit(f"inlierq uses {sys.version.split()[0]}; this setup targets Python 3.10.")
print("Installing into", sys.executable, flush=True)
PY

# Keep ABI-compatible dependencies pinned during every pip resolution.
constraints=$(mktemp)
trap 'rm -f -- "$constraints"' EXIT
cat > "$constraints" <<'PINS'
numpy<2
setuptools<70
opencv-python<4.12
yapf==0.40.1
PINS
pip_install() { "$py" -m pip install -c "$constraints" "$@"; }
pip_install numpy setuptools wheel
pip_install 'torch==2.0.1+cu118' 'torchvision==0.15.2+cu118' --index-url https://download.pytorch.org/whl/cu118
pip_install --only-binary=mmcv-full mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
pip_install mmdet==2.28.2 Pillow pycocotools

"$py" - "$root" <<'PY'
import sys
import numpy
import torch
from torchvision.datasets import CocoDetection
from pycocotools.coco import COCO
from mmcv import Config
from mmcv.ops import nms
from mmdet.apis import init_detector
sys.path.insert(0, sys.argv[1])
from Detector2D.detector_common import MODELS, detector_config
for model_name in MODELS:
    Config.fromfile(str(detector_config(model_name)))
boxes = torch.tensor([[0., 0., 5., 5.], [0., 0., 5., 5.]], device="cuda")
_, keep = nms(boxes, boxes.new_tensor([.9, .8]), .5)
if keep.tolist() != [0]:
    raise RuntimeError("Unexpected MMCV CUDA NMS result")
print(f"Setup OK: NumPy {numpy.__version__}, torch {torch.__version__}, {torch.cuda.get_device_name()}")
PY
