#!/usr/bin/env bash
set -euo pipefail
if (( $# > 2 )) || [[ ${2:-inlierq} != inlierq ]]; then
  echo "Usage: bash calibrate.sh [faster_rcnn|retinanet] [inlierq]" >&2
  exit 2
fi
exec bash "$(dirname -- "$0")/run.sh" "${1:-faster_rcnn}" calibrate
