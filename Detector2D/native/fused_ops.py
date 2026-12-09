"""Single-launch folded W4A4 convolutions, with optional direct packed-chain outputs."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from types import MethodType

import torch
from Detector2D.native.driver import PTR, check, driver
from Detector2D.native.layers import TensorCoreConv
from Detector2D.w4a4.smoothing_policy import skip_input


@lru_cache(None)
def module(context):
    data = Path(__file__).with_name("exact_int4_sm89.cubin").read_bytes()
    handle = PTR()
    check(driver().cuModuleLoadData(ct.byref(handle), ct.cast(ct.c_char_p(data), PTR)))
    return handle


@lru_cache(None)
def function(context, name):
    fn = PTR()
    check(driver().cuModuleGetFunction(ct.byref(fn), module(context), name.encode()))
    return fn


def launch(name, grid, x, *rest):
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        context = PTR()
        check(driver().cuCtxGetCurrent(ct.byref(context)))
        fn = function(context.value, name)
        args = [
            PTR(arg.data_ptr()) if isinstance(arg, torch.Tensor) else ct.c_int(arg)
            for arg in (x, *rest)
        ]
        pointers = (PTR * len(args))(*(ct.addressof(a) for a in args))
        check(driver().cuLaunchKernel(fn, *grid, 128, 1, 1, 0, stream.cuda_stream, pointers, None))


def fused(op, x, consumer, packed_input):
    oc, cg, kh, kw = op.shape
    groups = op.groups
    words = op.packed.shape[-1]
    if packed_input:
        if (
            x.ndim != 5
            or x.dtype != torch.int32
            or not x.is_contiguous()
            or x.device != op.packed.device
            or x.shape[-2:] != (groups, words)
        ):
            raise ValueError("Invalid packed activation")
        n, h, w = x.shape[:3]
    else:
        op.validate_input(x)
        x = x.contiguous()
        n, _, h, w = x.shape
    sh, sw = op.stride
    ph, pw = op.padding
    dh, dw = op.dilation
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    ocg = oc // groups
    if (
        min(n, h, w, oh, ow) < 1
        or max(
            x.numel(),
            op.packed.numel(),
            n * oc * oh * ow,
            n * h * w * groups * words,
            128 * kh * kw * cg,
        )
        >= 2**31
        or n * groups > 65535
        or (ocg + 7) // 8 > 65535
    ):
        raise ValueError("Geometry exceeds native launch/index/accumulator bounds")
    packed_output = consumer is not None
    if packed_output and (
        groups != 1
        or consumer.groups != 1
        or oc != consumer.shape[1]
        or oc % 32
        or not skip_input(consumer)
    ):
        raise ValueError("Invalid folded packed edge")
    if packed_output:
        out = x.new_empty((n, oh, ow, 1, oc // 8), dtype=torch.int32)
        tail = (consumer.smooth, consumer.activation_scale, consumer.zero)
    else:
        out = x.new_empty((n, oc, oh, ow), dtype=torch.float16)
        tail = ()
    params = (op.packed, op.correction, op.weight_scale, op.activation_scale, op.bias, out)
    geom = (kh, kw, sh, sw, ph, pw, dh, dw, op.zero)
    if packed_input:
        name = "conv_s4_relu_pack" if packed_output else "conv_s4"
        grid = ((oh * ow + 31) // 32, (ocg + 7) // 8, n * groups)
        launch(name, grid, x, *params, *tail, h, w, oh, ow, groups, ocg, words, *geom)
    else:
        name = "fused_conv_s4_relu_pack" if packed_output else "fused_conv_s4"
        grid = ((oh * ow + 31) // 32, (ocg + 31) // 32, n * groups)
        launch(
            name,
            grid,
            x,
            op.smooth,
            *params,
            h,
            w,
            oh,
            ow,
            groups,
            cg,
            ocg,
            words,
            *geom,
            int(x.dtype == torch.float16),
            *tail,
        )
    if op._fusion_observer is not None:
        op._fusion_observer(op, consumer, out)
    return out


def forward(self, x, next_conv=None):
    return fused(self, x, next_conv, False)


def from_packed(self, qa, next_conv=None):
    return fused(self, qa, next_conv, True)


def install(model, details):
    """Patch only the candidate model; leave the original CUTLASS implementation intact."""
    if torch.cuda.get_device_capability() != (8, 9):
        raise ValueError("This prebuilt kernel is for SM89 (RTX 4090)")
    names = details["int4_mma_layers"]
    if {n for n, m in model.named_modules() if isinstance(m, TensorCoreConv)} != set(names):
        raise ValueError("Unexpected INT4 layer coverage")
    for n in names:
        op = model.get_submodule(n)
        if not skip_input(op) or any(
            t.dtype != torch.float32
            for t in (op.smooth, op.bias, op.weight_scale, op.activation_scale)
        ):
            raise ValueError(f"{n}: need folded/disabled smoothing and FP32 metadata")
        op._fusion_observer = None
        op.forward = MethodType(forward, op)
        op.from_packed = MethodType(from_packed, op)
    return names
