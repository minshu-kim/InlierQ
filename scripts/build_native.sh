#!/usr/bin/env bash
# Build the CUDA helpers and the two W4A4 backends from source.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/.." && pwd)"
src="$root/Detector2D/native"
nvcc_bin="${NVCC:-nvcc}"
if ! command -v "$nvcc_bin" >/dev/null; then
  echo "Set NVCC to the CUDA compiler (11.8 or newer) for SM89." >&2
  exit 1
fi
include="${CUTLASS_INCLUDE_DIR:-$root/.build/cutlass/include}"
if [[ ! -f "$include/cutlass/gemm/device/gemm.h" ]]; then
  if [[ -n "${CUTLASS_INCLUDE_DIR:-}" ]]; then echo "Missing CUTLASS headers in $include" >&2; exit 1; fi
  mkdir -p "$root/.build"
  git clone --depth 1 --branch v3.2.1 https://github.com/NVIDIA/cutlass.git "$root/.build/cutlass"
fi
tmp="$(mktemp -d "$src/.build.XXXXXX")"
trap 'rm -rf -- "$tmp"' EXIT
"$nvcc_bin" -O3 -std=c++14 -arch=compute_75 -ptx "$src/int4.cu" -o "$tmp/int4.ptx"
"$nvcc_bin" -O3 -std=c++14 -arch=sm_89 -cubin "$src/int4.cu" -o "$tmp/int4_sm89.cubin"
"$nvcc_bin" -O3 -std=c++14 --prec-div=true --fmad=true -arch=sm_89 -cubin "$src/fused_int4.cu" -o "$tmp/exact_int4_sm89.cubin"
"$nvcc_bin" -O3 -std=c++17 --expt-relaxed-constexpr -shared -Xcompiler=-fPIC -arch=sm_89    -I"$include" "$src/cutlass_src/int4.cu" -o "$tmp/libinlierq_cutlass.so"
for file in int4.ptx int4_sm89.cubin exact_int4_sm89.cubin libinlierq_cutlass.so; do
  mv -f -- "$tmp/$file" "$src/$file"
done
echo "Built native inference kernels in $src"
