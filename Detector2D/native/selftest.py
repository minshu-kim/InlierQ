"""Small numerical acceptance checks for the CUDA kernels, outside benchmark timing."""

import torch
from torch import nn
from torch.nn import functional as F

from Detector2D.native.layers import PackedAWQConv, TensorCoreConv


@torch.no_grad()
def verify(kind, device="cuda:0"):
    if torch.cuda.get_device_capability(device) < (7, 5):
        raise RuntimeError("The native backend requires CUDA compute capability 7.5 or newer")
    rng = torch.Generator().manual_seed(941)
    if kind == "w4a16":
        op = nn.Conv2d(5, 11, 3, padding=1)
        weight = torch.randint(-7, 9, op.weight.shape, generator=rng).float() * 0.071
        scale = 0.1 + torch.rand(5, generator=rng)
        x = torch.randn(2, 5, 11, 7, generator=rng).to(device).half()
        mod = PackedAWQConv(op.to(device), {"weight": weight, "scale": scale}, 32)
        torch.testing.assert_close(mod.decoded_weight(), weight.to(device).half(), rtol=0, atol=0)
        expected = F.conv2d(
            x / scale.to(x)[None, :, None, None], weight.to(x), op.bias.half(), padding=1
        )
        torch.testing.assert_close(mod(x), expected, rtol=0, atol=0)
        return
    if torch.cuda.get_device_capability(device)[0] != 8:
        raise RuntimeError("CUTLASS INT4 build requires SM8x")
    for zero, cg, kernel, stride, dil in (
        (0, 5, 3, 2, 2),
        (7, 41, 1, 1, 1),
        (15, 37, 3, 1, 1),
        (8, 73, 1, 1, 1),
        (8, 160, 3, 2, 1),
        (3, 192, 1, 1, 1),
    ):
        op = nn.Conv2d(
            2 * cg, 70, kernel, groups=2, padding=kernel // 2, stride=stride, dilation=dil
        )
        x = torch.randint(-14, 15, (2, 2 * cg, 11, 13), generator=rng).float() * 0.125
        # Include half-way rounding, negative values, signed weights and nonzero biases.
        w = torch.randint(-7, 8, op.weight.shape, dtype=torch.int8, generator=rng)
        smooth = torch.randint(1, 4, (2 * cg,), generator=rng).float()
        scale = torch.tensor(0.25)
        ws = torch.linspace(0.015625, 0.125, 70)
        state = {
            "weight_codes": w,
            "weight_scale": ws,
            "smooth": smooth,
            "zero_point": torch.tensor(zero),
            "activation_scale": scale,
        }
        code = ((x / smooth[None, :, None, None] / scale).round() + zero).clamp(0, 15) - zero
        acc = F.conv2d(code, w.float(), None, stride, kernel // 2, dil, 2)
        expected = (
            acc * scale * ws[None, :, None, None] + op.bias.detach()[None, :, None, None]
        ).half()
        mod = TensorCoreConv(op.to(device), state)
        for dtype in (torch.float16, torch.float32):
            inp = x.to(device=device, dtype=dtype)
            split = mod(inp)
            torch.testing.assert_close(split.cpu(), expected, rtol=0.001, atol=0.001)
            torch.testing.assert_close(
                mod.from_packed(mod.pack_activation(inp)), split, rtol=0, atol=0
            )

    # Verify the compiled bottleneck edge and replay with two distinct input values.
    def make_layer(channels, outputs, kernel, z):
        op = nn.Conv2d(channels, outputs, kernel, padding=kernel // 2)
        return TensorCoreConv(
            op.to(device),
            {
                "weight_codes": torch.randint(
                    -7, 8, op.weight.shape, generator=rng, dtype=torch.int8
                ),
                "weight_scale": torch.rand(outputs, generator=rng) * 0.01 + 0.001,
                "zero_point": torch.tensor(z),
                "smooth": torch.rand(channels, generator=rng) + 0.25,
                "activation_scale": torch.tensor(0.125),
            },
        )

    a, b = make_layer(64, 96, 3, 3), make_layer(96, 40, 1, 14)
    x = torch.randn(1, 64, 9, 11, generator=rng).to(device).half()

    def chain():
        return b.from_packed(a(x, next_conv=b))

    def reference():
        return b(a(x).relu())

    torch.testing.assert_close(chain(), reference(), rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = chain()
    for _ in range(2):
        x.neg_()
        expected = reference()
        graph.replay()
        torch.testing.assert_close(y, expected, rtol=0, atol=0)

    # Power-of-two factors make the change in FP16 rounding location exact here.
    from Detector2D.native.smooth_fold import fold_edge

    a, b = make_layer(64, 96, 3, 3), make_layer(96, 40, 1, 14)
    b.smooth.copy_(2.0 ** (torch.arange(96, device=device) % 3 - 1))
    expected = b.pack_activation(a(x).relu())
    fold_edge(a, b)
    torch.testing.assert_close(b.pack_activation(a(x).relu()), expected, atol=0, rtol=0)
    torch.testing.assert_close(a(x, next_conv=b), expected, atol=0, rtol=0)


if __name__ == "__main__":
    for variant in ("w4a16", "w4a4"):
        verify(variant)
        print(f"{variant} native CUDA parity passed", flush=True)
