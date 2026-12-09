#!/usr/bin/env bash
# InlierQ AWQ: groupwise affine W4, FP16 activations, top 5% inlier patches.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
model=${1:-faster_rcnn}
if [[ $# -gt 1 || ( "$model" != faster_rcnn && "$model" != retinanet ) ]]; then
  echo "Usage: bash scripts/run_detector2d_w4a16.sh [faster_rcnn|retinanet]" >&2
  exit 2
fi

export SAMPLES=${SAMPLES:-64}
export SEED=${SEED:-1005}
export GROUP_SIZE=${GROUP_SIZE:-64}
export INLIER_RATIO=${INLIER_RATIO:-0.05}
export OUTPUT_DIR=${OUTPUT_DIR:-"$root/results/${model}_inlierq_w4a16_g${GROUP_SIZE}_seed${SEED}_$(date +%Y%m%d_%H%M%S)"}

# Leave --alpha-steps and --clip-steps unset. Explicit overrides use different endpoints.
# The AWQ grid uses 20 alphas (0 to 0.95) and 10 clipping ratios (1 to 0.55).
echo "W4A16 | $model | samples=$SAMPLES seed=$SEED group=$GROUP_SIZE keep=$INLIER_RATIO"
echo "Output: $OUTPUT_DIR"
exec bash "$root/Detector2D/w4a16/run.sh" "$model" all
