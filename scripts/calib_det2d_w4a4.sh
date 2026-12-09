#!/usr/bin/env bash
# Boundary-off InlierQ SmoothQuant: calibrate, reconstruct, pack and validate.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
model=${1:-faster_rcnn}
if [[ $# -gt 1 || ( "$model" != faster_rcnn && "$model" != retinanet ) ]]; then
  echo "Usage: bash scripts/run_detector2d_w4a4.sh [faster_rcnn|retinanet]" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}
export TORCH_HOME=${TORCH_HOME:-"$root/model_cache"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
export COCO_ROOT=${COCO_ROOT:-"$root/data/coco"}
export SAMPLES=${SAMPLES:-64}
export SEED=${SEED:-1005}

# Fit the two-component GMM by EM. Search 11 smoothing exponents on the selected patches.
export INLIER_THRESHOLD=${INLIER_THRESHOLD:-0.9}
export PATCH_CAPACITY=${PATCH_CAPACITY:-4096}
export PATCH_BATCH=${PATCH_BATCH:-128}
export LAYERS_PER_PASS=${LAYERS_PER_PASS:-4}
# AdamW fits W4 and A4 scales; the A4 zero-point stays fixed.
export STEPS=${STEPS:-1000}
export LR=${LR:-0.01}
export BLOCK_STEPS=${BLOCK_STEPS:-1000}
export BLOCK_LR=${BLOCK_LR:-0.001}

out=${OUTPUT_DIR:-"$root/results/${model}_w4a4_boundary_off_seed${SEED}_$(date +%Y%m%d_%H%M%S)"}
native="$root/Detector2D/native"
if [[ ! -f "${INLIERQ_CUTLASS_LIB:-$native/libinlierq_cutlass.so}" || ! -f "$native/int4_sm89.cubin" ]]; then
  bash "$root/scripts/build_native.sh"
fi

echo "W4A4 | $model | samples=$SAMPLES seed=$SEED posterior=$INLIER_THRESHOLD"
echo "Output: $out"
fit="$root/Detector2D/w4a4/run.sh"
OUTPUT_DIR="$out/layerwise" bash "$fit" "$model" calibrate
SOURCE_RUN="$out/layerwise" OUTPUT_DIR="$out/block" bash "$fit" "$model" block-only

pack=(--model "$model" --input "$out/block" --output "$out/packed.pt")
if [[ -n "${CHECKPOINT:-}" ]]; then pack+=(--checkpoint "$CHECKPOINT"); fi
python -u -m Detector2D.pack "${pack[@]}"
python -u -m Detector2D.native.validate_packed --model "$model" \
  --packed-model "$out/packed.pt" --fold-smooth --data "$COCO_ROOT" --output "$out/coco_metrics.json"
