"""Run CUTLASS INT4 contractions on the PyTorch stream. All tensor storage is caller-owned."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F

from Detector2D.w4a4.smoothing_policy import skip_input

BACKEND = "NVIDIA CUTLASS 3.2.1 signed INT4 TensorOp"
P, C_INT = ct.c_void_p, ct.c_int


@lru_cache(maxsize=1)
def library():
    path = Path(
        os.environ.get("INLIERQ_CUTLASS_LIB", Path(__file__).with_name("libinlierq_cutlass.so"))
    )
    if not path.is_file():
        raise RuntimeError(f"Missing {path}. Run bash build_cutlass.sh in the CUTLASS package.")
    lib = ct.CDLL(str(path.resolve()))
    if lib.iq_abi() != 2:
        raise RuntimeError("Incompatible InlierQ CUTLASS library; rerun build_cutlass.sh")
    lib.iq_status.argtypes = [C_INT]
    lib.iq_status.restype = ct.c_char_p
    lib.iq_compute.argtypes = [P] * 3 + [C_INT] * 16 + [P]
    lib.iq_finish.argtypes = [P] * 8 + [C_INT] * 8 + [P]
    return lib


def pad_filter(packed, groups):
    """Only materialize a new buffer when a group needs output-channel alignment."""
    oc, r, s, words = packed.shape
    k = oc // groups
    tail = (-k) % 4
    if not tail:
        return None
    grouped = packed.reshape(groups, k, r, s, words)
    return F.pad(grouped, (0, 0, 0, 0, 0, 0, 0, tail)).contiguous()


def activation_operand(qa, padding, zero):
    # The integer zero inserted by CUTLASS represents a real zero only when z == 8.
    ph, pw = padding
    if (ph or pw) and zero != 8:
        word = ct.c_int32(((zero - 8) & 15) * 0x11111111).value
        qa = F.pad(qa, (0, 0, 0, 0, pw, pw, ph, ph), value=word)
        ph = pw = 0
    return qa.permute(3, 0, 1, 2, 4).contiguous(), ph, pw


def run(op, qa, consumer=None):
    if (
        qa.ndim != 5
        or qa.dtype != torch.int32
        or not qa.is_contiguous()
        or qa.device != op.packed.device
        or qa.shape[-2:] != (op.groups, op.packed.shape[-1])
    ):
        raise ValueError("Expected grouped NHWC INT4 words matching this layer")
    if not qa.is_cuda or torch.cuda.get_device_capability(qa.device)[0] != 8:
        raise RuntimeError("This CUTLASS build targets SM8x GPUs such as the RTX 4090")
    if any(
        t.dtype != torch.float32 for t in (op.smooth, op.weight_scale, op.activation_scale, op.bias)
    ):
        raise RuntimeError("CUTLASS requires FP32 quantizer metadata")
    n, h, w, groups, words = qa.shape
    oc, _, r, s = op.shape
    k = oc // groups
    kp = (k + 3) // 4 * 4
    sh, sw = op.stride
    dh, dw = op.dilation
    ph, pw = op.padding
    oh = (h + 2 * ph - dh * (r - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (s - 1) - 1) // sw + 1
    if (
        min(n, oh, ow) < 1
        or max(
            n * oh * ow * kp * groups,
            n * (h + 2 * ph) * (w + 2 * pw) * words * 8,
            kp * r * s * words * 8,
            128 * r * s * op.shape[1],
        )
        >= 2**31
    ):
        raise ValueError("Geometry exceeds INT4 accumulator or CUTLASS indexing limits")
    if consumer is not None and (
        groups != 1 or consumer.groups != 1 or oc != consumer.shape[1] or oc % 32
    ):
        raise ValueError("Incompatible packed producer/consumer")
    lib = library()
    with torch.cuda.device(qa.device):
        stream = torch.cuda.current_stream(qa.device)
        timer = getattr(op, "_cutlass_timing", None)
        end = timer("conv_s4", stream) if timer else None
        a, ph, pw = activation_operand(qa, op.padding, op.zero)
        b = op.packed if op.aligned_filter is None else op.aligned_filter
        acc = qa.new_empty((groups, n, oh, ow, kp))
        st = lib.iq_compute(
            a.data_ptr(),
            b.data_ptr(),
            acc.data_ptr(),
            n,
            a.shape[2],
            a.shape[3],
            words * 8,
            kp,
            groups,
            r,
            s,
            ph,
            pw,
            sh,
            sw,
            dh,
            dw,
            oh,
            ow,
            stream.cuda_stream,
        )
        if st:
            raise RuntimeError(
                f"CUTLASS {lib.iq_status(st).decode()} for {op.shape}, input {tuple(qa.shape)}"
            )
        if consumer is None:
            out = qa.new_empty((n, oc, oh, ow), dtype=torch.float16)
            ns, nx, nz = None, None, 0
        else:
            out = qa.new_empty((n, oh, ow, 1, oc // 8))
            ns = None if skip_input(consumer) else consumer.smooth.data_ptr()
            nx, nz = consumer.activation_scale.data_ptr(), consumer.zero
        st = lib.iq_finish(
            acc.data_ptr(),
            op.correction.data_ptr(),
            op.weight_scale.data_ptr(),
            op.activation_scale.data_ptr(),
            op.bias.data_ptr(),
            out.data_ptr(),
            ns,
            nx,
            nz,
            n,
            oh,
            ow,
            groups,
            k,
            kp,
            int(consumer is not None),
            stream.cuda_stream,
        )
        if st:
            raise RuntimeError(f"CUTLASS output conversion failed with CUDA status {st}")
        if end is not None:
            end.record(stream)
        return out
