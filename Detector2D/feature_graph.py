"""CUDA Graph replay of MMDetection's backbone and FPN at the original image shape."""

import json
import math
from collections import OrderedDict
from time import perf_counter

import torch


def feature_errors(actual, expected, *, mixed=False, mode="bounded", path="fpn"):
    """Check every element and whole-level relative L2. All reductions use FP32."""
    if isinstance(expected, torch.Tensor):
        if (
            not isinstance(actual, torch.Tensor)
            or actual.shape != expected.shape
            or actual.dtype != expected.dtype
            or actual.device != expected.device
        ):
            raise ValueError(f"{path}: feature metadata mismatch")
        if actual.numel() == 0:
            raise ValueError(f"{path}: empty feature")
        half = mixed or expected.dtype == torch.float16
        # Eight FP16 epsilons at unit magnitude, plus the original relative tolerance.
        atol = 8 * 2**-10 if half and mode == "bounded" else 1e-3
        a, e = actual.detach().float(), expected.detach().float()
        err = (a - e).abs()
        magnitude = e.abs()
        norm = float(torch.linalg.vector_norm(e))
        dn = float(torch.linalg.vector_norm(err))
        finite = math.isfinite(dn) and math.isfinite(norm)
        rel_l2 = dn / norm if norm > 0 else (0.0 if dn == 0 else math.inf)
        strict_bad = int((err > 1e-3 + 1e-3 * magnitude).sum())
        bad = strict_bad if atol == 1e-3 else int((err > atol + 1e-3 * magnitude).sum())
        check_norm = half and mode == "bounded"
        passed = finite and bad == 0 and (not check_norm or rel_l2 <= 1e-3)
        return [
            {
                "level": path,
                "shape": list(a.shape),
                "dtype": str(expected.dtype),
                "elements": a.numel(),
                "finite": finite,
                "max_abs": float(err.max()) if finite else None,
                "relative_l2": rel_l2 if math.isfinite(rel_l2) else None,
                "strict_mismatches": strict_bad,
                "mismatches": bad,
                "atol": atol,
                "rtol": 1e-3,
                "relative_l2_limit": 1e-3 if check_norm else None,
                "passed": passed,
            }
        ]
    if not isinstance(expected, (tuple, list)) or type(actual) is not type(expected):
        raise TypeError("Expected tensors or matching feature pyramid sequences")
    if not expected or len(actual) != len(expected):
        raise ValueError("Feature pyramid coverage mismatch")
    return [
        row
        for i, (a, b) in enumerate(zip(actual, expected))
        for row in feature_errors(a, b, mixed=mixed, mode=mode, path=f"{path}[{i}]")
    ]


def features_equal(actual, expected):
    for row in feature_errors(actual, expected, mode="strict"):
        if not row["passed"]:
            raise AssertionError(f"Feature mismatch: {row}")


def static_input(x):
    # empty_like may canonicalize singleton strides. Preserve the actual NCHW layout.
    return torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)


def parity_probes(x):
    """Change values without changing any shape/stride used for convolution dispatch."""
    yield "image", x
    # Out-of-place negation can canonicalize a singleton batch stride (e.g. 3 -> C*H*W).
    negative = static_input(x)
    negative.copy_(x).neg_()
    yield "negated", negative


def check_probe_layout(probe, static):
    if (
        probe.shape != static.shape
        or probe.stride() != static.stride()
        or probe.dtype != static.dtype
        or probe.device != static.device
    ):
        raise RuntimeError("Graph parity probe has a different layout from the captured input")


class _FeatureReady(Exception):
    """Exit an untimed setup pass before executing any detector head."""


class FeatureGraphs:
    """Cache fixed-address graphs by input signature. Never fall back inside timed forwards."""

    def __init__(self, model, capacity=2, *, parity="bounded", log_path=None):
        if model.training or capacity < 1:
            raise ValueError("Graph capture requires an eval model and a positive cache capacity")
        if parity not in ("strict", "bounded"):
            raise ValueError("Unknown graph parity policy")
        self.parity, self.log_path = parity, log_path
        self.original = model.extract_feat
        self.capacity = capacity
        self.cache = OrderedDict()
        self.shapes = set()
        self.verified = set()
        self.captures = self.evictions = self.replays = 0
        self.setup_s = 0.0
        self.allow_capture = False
        model.extract_feat = self.extract

    def prepare(self, model, image, meta):
        # Call through the real detector to enter MMCV's own AMP and dtype contexts.
        if tuple(image.shape) in self.shapes:
            return
        torch.cuda.synchronize()
        start = perf_counter()
        self.allow_capture = True
        try:
            model(return_loss=False, rescale=True, img=[image], img_metas=[[dict(meta)]])
        except _FeatureReady:
            pass
        finally:
            self.allow_capture = False
        torch.cuda.synchronize()
        self.setup_s += perf_counter() - start
        if tuple(image.shape) not in self.shapes:
            raise RuntimeError("Detector did not invoke the captured extract_feat at this shape")

    def extract(self, x):
        key = (
            tuple(x.shape),
            tuple(x.stride()),
            x.dtype,
            x.device,
            torch.is_autocast_enabled(),
            torch.get_autocast_gpu_dtype(),
        )
        if key not in self.cache:
            if not self.allow_capture:
                raise RuntimeError(f"Unprepared graph signature during timed forward: {key}")
            if len(self.cache) == self.capacity:
                torch.cuda.synchronize()
                old, _entry = self.cache.popitem(last=False)
                del _entry
                self.shapes.discard(old[0])
                self.evictions += 1
            self.cache[key] = self.capture(x, key)
            self.shapes.add(key[0])
            self.captures += 1
        if self.allow_capture:
            raise _FeatureReady
        self.cache.move_to_end(key)
        graph, static, output = self.cache[key]
        static.copy_(x)
        graph.replay()
        self.replays += 1
        return output

    def capture(self, x, key):
        static = static_input(x)
        static.copy_(x)
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        # A private graph pool owns intermediate tensors and captured AMP weight casts.
        with torch.cuda.amp.autocast(enabled=key[-2], dtype=key[-1], cache_enabled=False):
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.original(static)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = self.original(static)
        if key not in self.verified:
            # Compare with the detector's normal eager AMP context, using two inputs.
            for label, probe in parity_probes(x):
                check_probe_layout(probe, static)
                static.copy_(probe)
                graph.replay()
                torch.cuda.current_stream(x.device).synchronize()
                ref = self.original(probe)
                mixed = x.dtype == torch.float16 or (key[-2] and key[-1] == torch.float16)

                def compare(a, b):
                    return feature_errors(a, b, mixed=mixed, mode=self.parity)

                rows = compare(output, ref)
                record = {
                    "probe": label,
                    "signature": str(key),
                    "mode": self.parity,
                    "probe_stride": list(probe.stride()),
                    "static_stride": list(static.stride()),
                    "graph_vs_eager": rows,
                }
                if any(r["strict_mismatches"] or not r["passed"] for r in rows):
                    # Separate input allocation/layout effects from capture/replay effects.
                    same = self.original(static)
                    record["graph_vs_same_buffer_eager"] = compare(output, same)
                    record["same_buffer_eager_vs_eager"] = compare(same, ref)
                    del same
                del ref
                if self.log_path is not None:
                    with self.log_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record, allow_nan=False) + "\n")
                for name in ("graph_vs_eager", "graph_vs_same_buffer_eager"):
                    for r in record.get(name, []):
                        if not r["passed"]:
                            raise AssertionError(
                                f"{name} ({label}) failed at {r['level']}: max_abs={r['max_abs']}, "
                                f"relative_l2={r['relative_l2']}, mismatches={r['mismatches']}; "
                                f"see {self.log_path}"
                            )
            self.verified.add(key)
        return graph, static, output

    def report(self):
        return {
            "scope": "extract_feat (backbone + FPN); detection heads and NMS eager",
            "parity_policy": self.parity,
            "capacity": self.capacity,
            "captures": self.captures,
            "evictions": self.evictions,
            "verified_signatures": len(self.verified),
            "all_replays": self.replays,
            "excluded_setup_s": self.setup_s,
        }
