import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F

from Detector2D.native.layers import TensorCoreConv
from Detector2D.native.smooth_fold import fold_edge, fold_model
from Detector2D.w4a4.quantization import W4A16Conv


def make(cin, cout, kind, groups=1):
    conv = nn.Conv2d(cin, cout, 1, groups=groups)
    state = {
        "weight_codes": torch.randint(-7, 8, conv.weight.shape, dtype=torch.int8),
        "smooth": torch.linspace(0.31, 2.75, cin),
        "weight_scale": torch.linspace(0.01, 0.5, cout),
        "activation_scale": torch.tensor(0.25),
        "zero_point": torch.tensor(3),
    }
    return kind(conv, state)


def output(layer, x):
    if isinstance(layer, W4A16Conv):
        return layer.op(x)
    words = layer.packed[:, 0, 0, 0].long()
    codes = torch.stack([(((words >> (4 * i)) & 15) ^ 8) - 8 for i in range(layer.shape[1])], 1)
    weight = (codes * layer.weight_scale[:, None]).reshape(layer.shape)
    return F.conv2d(x, weight, layer.bias, groups=layer.groups)


class FoldTests(unittest.TestCase):
    def test_channel_algebra_and_no_double_scaling(self):
        for a in (TensorCoreConv, W4A16Conv):
            for b in (TensorCoreConv, W4A16Conv):
                p, c = make(6, 8, a, 2), make(8, 8, b, 2)
                before = copy.deepcopy(c.state_dict())
                codes = p.packed.clone() if a == TensorCoreConv else None
                x = torch.randn(2, 6, 3, 7)
                expected = output(p, x).relu() / c.smooth.view(1, -1, 1, 1)
                fold_edge(p, c)
                torch.testing.assert_close(output(p, x).relu(), expected)
                for k, v in before.items():
                    torch.testing.assert_close(c.state_dict()[k], v, rtol=0, atol=0)
                if codes is not None:
                    self.assertTrue(torch.equal(p.packed, codes))
                self.assertTrue(c.input_smooth_folded)
                if b == W4A16Conv:
                    self.assertIs(c.smoothed_input(x), x)
                with self.assertRaisesRegex(ValueError, "already"):
                    fold_edge(p, c)

    def test_topology_allowlist_and_idempotence(self):
        cls = type("Bottleneck", (nn.Module,), {"__module__": "mmdet.models.backbones.resnet"})
        m = nn.Module()
        for name, plugins, norm in [
            ("safe", False, nn.Identity()),
            ("plugin", True, nn.Identity()),
            ("normalized", False, nn.BatchNorm2d(8)),
        ]:
            block = cls()
            block.with_plugins = plugins
            block.relu = nn.ReLU()
            block.norm1, block.norm2 = norm, nn.Identity()
            block.conv1, block.conv2, block.conv3 = [
                make(8, 8, t) for t in (TensorCoreConv, W4A16Conv, TensorCoreConv)
            ]
            block.downsample = make(8, 8, W4A16Conv)
            setattr(m, name, block)
        report = fold_model(m)
        self.assertEqual(
            {r["consumer"] for r in report["folded"]},
            {"safe.conv2", "safe.conv3", "normalized.conv3"},
        )
        self.assertIn("safe.conv1", report["retained_input_smoothing"])
        self.assertIn("safe.downsample", report["retained_input_smoothing"])
        self.assertIn("normalized.conv2", report["retained_input_smoothing"])
        self.assertIs(fold_model(m), report)

    def test_invalid_scale_does_not_modify_producer(self):
        a, b = make(6, 8, TensorCoreConv), make(8, 8, TensorCoreConv)
        old = a.weight_scale.clone()
        b.smooth[0] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            fold_edge(a, b)
        self.assertTrue(torch.equal(old, a.weight_scale))

    def test_folded_encoding_dispatch(self):
        from unittest.mock import Mock

        a, b = make(6, 8, TensorCoreConv), make(8, 8, TensorCoreConv)
        x = torch.ones(1, 8, 3, 3)
        b._launch = Mock()
        b.pack_activation(x)
        self.assertEqual(b._launch.call_args.args[0], "encode_a4")
        fold_edge(a, b)
        b.pack_activation(x)
        self.assertEqual(b._launch.call_args.args[0], "encode_folded_a4")
