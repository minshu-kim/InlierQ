#!/usr/bin/env bash
# Calibrate InlierQ on train2017, then evaluate the same checkpoint on val2017.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../.." && pwd)
model=${1:?Usage: run.sh faster_rcnn|retinanet [all|calibrate|eval]}
phase=${2:-all}
case "$model" in faster_rcnn|retinanet) ;; *) echo "Unknown model: $model" >&2; exit 2 ;; esac
case "$phase" in
  all|calibrate) output=${OUTPUT_DIR:-$root/results/${model}_inlierq_w4a16_$(date +%Y%m%d_%H%M%S)} ;;
  eval) output=${OUTPUT_DIR:?Set OUTPUT_DIR to the calibrated run directory} ;;
  *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}
export TORCH_HOME=${TORCH_HOME:-$root/model_cache}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
common=(--model "$model" --data "${COCO_ROOT:-$root/data/coco}" --output "$output")
if [[ -n "${CHECKPOINT:-}" ]]; then common+=(--checkpoint "$CHECKPOINT"); fi

if [[ "$phase" != eval ]]; then
  fit=(--samples "${SAMPLES:-64}" --seed "${SEED:-1005}" --group-size "${GROUP_SIZE:-64}"
       --inlier-ratio "${INLIER_RATIO:-0.05}")
  if [[ -n "${REFERENCE_SETTINGS:-}" ]]; then fit+=(--reference-settings "$REFERENCE_SETTINGS"); fi
  python -u "$here/run.py" calibrate "${common[@]}" "${fit[@]}"
fi
if [[ "$phase" != calibrate ]]; then
  if [[ -n "${LIMIT:-}" ]]; then common+=(--limit "$LIMIT"); fi
  python -u "$here/run.py" eval "${common[@]}"
fi
