"""Launch bundled PTX on PyTorch's current stream via the CUDA Driver API."""

import ctypes as ct
import sys
from functools import cache, lru_cache
from importlib.resources import files

import torch

PTR = ct.c_void_p
U32 = ct.c_uint


@lru_cache(maxsize=1)
def driver():
    lib = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
    prototypes = {
        "cuCtxGetCurrent": [ct.POINTER(PTR)],
        "cuModuleLoadData": [ct.POINTER(PTR), PTR],
        "cuModuleGetFunction": [ct.POINTER(PTR), PTR, ct.c_char_p],
        "cuLaunchKernel": [PTR, *([U32] * 7), PTR, ct.POINTER(PTR), ct.POINTER(PTR)],
        "cuGetErrorString": [ct.c_int, ct.POINTER(ct.c_char_p)],
    }
    for name, args in prototypes.items():
        getattr(lib, name).argtypes = args
    return lib


def check(status):
    if status:
        reason = ct.c_char_p()
        driver().cuGetErrorString(status, ct.byref(reason))
        raise RuntimeError(f"CUDA INT4 backend: {status} {reason.value!r}")


@cache
def module(context):
    handle = PTR()
    binary = "int4_sm89.cubin" if torch.cuda.get_device_capability() == (8, 9) else "int4.ptx"
    ptx = files(__package__).joinpath(binary).read_bytes()
    check(driver().cuModuleLoadData(ct.byref(handle), ct.cast(ct.c_char_p(ptx), PTR)))
    return handle


@cache
def function(context, name):
    handle = PTR()
    check(driver().cuModuleGetFunction(ct.byref(handle), module(context), name.encode()))
    return handle


def launch(name, grid, threads, *args, timing=None):
    if name not in ("encode_folded_a4", "encode_a4", "decode_w4"):
        raise ValueError(f"Legacy convolution kernel disabled: {name}")
    device = args[0].device
    if device.type != "cuda":
        raise RuntimeError("The native INT4 backend requires CUDA")
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        context = PTR()
        check(driver().cuCtxGetCurrent(ct.byref(context)))
        fn = function(context.value, name)
        params = [
            PTR(arg.data_ptr()) if isinstance(arg, torch.Tensor) else ct.c_int(arg) for arg in args
        ]
        pointers = (PTR * len(params))(*(ct.addressof(arg) for arg in params))
        end_event = (
            timing("encode_a4" if name == "encode_folded_a4" else name, stream)
            if timing is not None
            else None
        )
        check(
            driver().cuLaunchKernel(fn, *grid, threads, 1, 1, 0, stream.cuda_stream, pointers, None)
        )
        if end_event is not None:
            end_event.record(stream)
