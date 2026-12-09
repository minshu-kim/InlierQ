#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
model=${1:?Usage: run.sh faster_rcnn|retinanet [all|block|block-only|layerwise|calibrate|eval]}
phase=${2:-all}
case "$model" in faster_rcnn|retinanet) ;; *) echo "Unknown model: $model" >&2; exit 2 ;; esac
selection=(--inlier-threshold "${INLIER_THRESHOLD:-0.9}")
case "$phase" in
  all|block|block-only) output=${OUTPUT_DIR:-$root/results/${model}_inlierq_w4a4_block_$(date +%Y%m%d_%H%M%S)} ;;
  layerwise|calibrate) output=${OUTPUT_DIR:-$root/results/${model}_inlierq_w4a4_layerwise_$(date +%Y%m%d_%H%M%S)} ;;
  eval) output=${OUTPUT_DIR:?Set OUTPUT_DIR to the run directory} ;;
  *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}
export TORCH_HOME=${TORCH_HOME:-$root/model_cache}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
common=(--model "$model"
        --data "${COCO_ROOT:-$root/data/coco}")
if [[ -n "${CHECKPOINT:-}" ]]; then common+=(--checkpoint "$CHECKPOINT"); fi

source_run=${SOURCE_RUN:-}
if [[ "$phase" == calibrate || "$phase" == layerwise || ( "$phase" == all && -z "$source_run" ) ]]; then
  fit=(--samples "${SAMPLES:-64}" --seed "${SEED:-1005}"
       "${selection[@]}" --lr "${LR:-0.01}"
       --patch-capacity "${PATCH_CAPACITY:-4096}" --patch-batch "${PATCH_BATCH:-128}"
       --layers-per-pass "${LAYERS_PER_PASS:-4}")
  if [[ -n "${STEPS:-}" ]]; then fit+=(--steps "$STEPS"); fi
  if [[ -n "${REFERENCE_SETTINGS:-}" ]]; then fit+=(--reference-settings "$REFERENCE_SETTINGS"); fi
  init_output=$output
  if [[ "$phase" == all ]]; then
    init_output="${output}_layerwise"
    source_run=$init_output
  fi
  python -u "$here/run.py" calibrate "${common[@]}" --output "$init_output" "${fit[@]}"
fi
if [[ "$phase" == block || "$phase" == block-only || "$phase" == all ]]; then
  block=("${selection[@]}" --block-lr "${BLOCK_LR:-0.001}")
  if [[ -n "${BLOCK_STEPS:-}" ]]; then block+=(--block-steps "$BLOCK_STEPS"); fi
  block+=(--source-run "${source_run:?Set SOURCE_RUN to the layer-wise run directory}")
  if [[ -n "${BLOCK_CACHE_DIR:-}" ]]; then block+=(--cache-dir "$BLOCK_CACHE_DIR"); fi
  python -u "$here/run.py" reconstruct "${common[@]}" --output "$output" "${block[@]}"
fi
if [[ "$phase" != calibrate && "$phase" != block-only ]]; then
  if [[ -n "${LIMIT:-}" ]]; then common+=(--limit "$LIMIT"); fi
  python -u "$here/run.py" eval "${common[@]}" --output "$output"
fi
