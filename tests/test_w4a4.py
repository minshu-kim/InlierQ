"""CPU checks using synthetic images; no COCO data or checkpoints are required."""

import contextlib
import copy
import io
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from Detector2D.w4a4 import calibration, checkpoints, run
from Detector2D.w4a4.inliers import InlierBank, input_patches
from Detector2D.w4a4.quantization import (
    FP16Layer,
    LearnableW4,
    W4A4Conv,
    W4A16Conv,
    a4,
    calibrate_layer,
    patch_outputs,
    smooth_scale,
    w4_parameters,
)
from Detector2D.w4a4.selection import GaussianInliers, select_maps
from tests.detectors import SyntheticDetector


class QuantizationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(105)

    def test_selected_sites_and_exact_ranges_before_reservoir(self):
        op = nn.Conv2d(1, 1, 1)
        image = torch.arange(41.0).reshape(1, 1, 1, 41)
        gradient = torch.zeros_like(image)
        gradient[..., [4, 5, 6]] = 8
        expected = [4, 5, 6]
        self.assertEqual(
            select_maps(gradient, image, GaussianInliers(), Counter())[0].tolist(), expected
        )
        bank = InlierBank(op, 2, 105)
        for _ in range(2):
            bank.add(image, op(image), gradient, GaussianInliers())
        self.assertEqual(bank.count, 6)
        self.assertEqual(len(bank.targets), 2)
        self.assertEqual((bank.low.item(), bank.high.item()), (4.0, 6.0))
        self.assertTrue(torch.all((bank.patches >= 4) & (bank.patches <= 6)))
        torch.testing.assert_close(
            bank.targets, F.linear(bank.patches.flatten(1), op.weight.flatten(1), op.bias)
        )

    def test_patches_match_strided_dilated_grouped_convolution(self):
        op = nn.Conv2d(6, 8, (3, 2), stride=(2, 1), padding=(2, 1), dilation=(2, 1), groups=2)
        x = torch.randn(1, 6, 9, 11)
        y = op(x)
        sites = torch.arange(y.shape[2] * y.shape[3])
        rows = input_patches(op, x[0], sites, y.shape[-1])
        expected = F.unfold(x, op.kernel_size, op.dilation, op.padding, op.stride)
        torch.testing.assert_close(rows.flatten(1), expected[0].T)
        torch.testing.assert_close(patch_outputs(rows, op.weight, op.bias, 2), y[0].flatten(1).T)

    def test_uncapped_search_selects_minimum_inlier_conv_error(self):
        op = nn.Conv2d(4, 6, 3, padding=1, groups=2)
        x = torch.randn(2, 4, 13, 9)
        y = op(x)
        grads = torch.randn_like(y)
        sites = select_maps(grads, y, GaussianInliers(), Counter())
        bank = InlierBank(op, 0, 900)
        bank.add(x, y, grads, GaussianInliers())
        alphas = [0.0, 0.5, 1.0]
        _, report = calibrate_layer(op, bank, alphas=alphas, steps=1, batch=4, lr=0.01, seed=4)
        self.assertEqual(report["cached_sites"], sum(row.numel() for row in sites))
        errors = []
        for alpha in alphas:
            smooth = smooth_scale(op, torch.maximum(bank.low.abs(), bank.high.abs()), alpha)
            codes, w_step = w4_parameters(op, smooth)
            lo, hi = (bank.low / smooth).min().clamp_max(0), (bank.high / smooth).max().clamp_min(0)
            step = (hi - lo) / 15
            zero = (-lo / step).round().clamp(0, 15)
            prediction = F.conv2d(
                a4(x / smooth[:, None, None], step, zero),
                codes * w_step[:, None, None, None],
                op.bias,
                padding=1,
                groups=2,
            )
            delta = torch.cat(
                [sample.flatten(1)[:, idx] for sample, idx in zip(prediction - y, sites)], dim=1
            )
            errors.append(delta.square().mean().item())
        self.assertEqual(report["alpha"], alphas[errors.index(min(errors))])
        self.assertAlmostEqual(report["initial_mse"], min(errors), places=6)

    def test_boundary_no_alpha_search_and_original_activation_range(self):
        op = nn.Conv2d(4, 6, 3, padding=1)
        x = torch.randn(1, 4, 11, 9)
        y = op(x)
        bank = InlierBank(op, 0, 3)
        bank.add(x, y, torch.randn_like(y), GaussianInliers())
        with patch(
            "Detector2D.w4a4.quantization.smooth_scale",
            side_effect=AssertionError("unexpected search"),
        ):
            state, report = calibrate_layer(
                op, bank, alphas=[0.5], steps=1, batch=4, lr=0.01, seed=4, smoothing_enabled=False
            )
        self.assertIsNone(report["alpha"])
        self.assertFalse(state["smoothing_enabled"])
        torch.testing.assert_close(state["smooth"], torch.ones(4))
        step = (bank.high.max().clamp_min(0) - bank.low.min().clamp_max(0)) / 15
        self.assertAlmostEqual(report["initial_scale"], step.item(), places=6)
        w = W4A4Conv(op, state)
        self.assertIs(w.smoothed_input(x), x)

    def test_w4_per_output_channel_and_local_smoothing(self):
        op = nn.Conv2d(6, 8, 3, groups=2, padding=1, bias=False)
        x = torch.randn(1, 6, 5, 5)
        scale = smooth_scale(op, x.abs().amax((0, 2, 3)), 0.6)
        codes, steps = w4_parameters(op, scale)
        scaled = op.weight.reshape(2, 4, 3, 3, 3) * scale.reshape(2, 1, 3, 1, 1)
        scaled = scaled.reshape_as(op.weight)
        torch.testing.assert_close(steps, scaled.flatten(1).abs().amax(1) / 7)
        self.assertEqual(codes.dtype, torch.int8)
        self.assertTrue(torch.all((codes >= -7) & (codes <= 7)))
        torch.testing.assert_close(
            F.conv2d(x / scale[:, None, None], scaled, padding=1, groups=2), op(x)
        )

    def test_a4_integer_forward_has_scale_gradient_only(self):
        x = torch.tensor([-100.0, -0.4, 0.0, 1.0, 100.0])
        step = torch.tensor(0.5, requires_grad=True)
        zero = torch.tensor(3.2, requires_grad=True)
        y = a4(x, step, zero, learn=True)
        torch.testing.assert_close(y, torch.tensor([-1.5, -0.5, 0.0, 1.0, 6.0]))
        torch.testing.assert_close(y, a4(x, step, zero))
        y[-1].backward()
        self.assertIsNone(zero.grad)
        self.assertNotEqual(float(step.grad), 0.0)

    def test_w4_requantizes_the_fp_kernel_when_a_scale_crosses_a_rounding_boundary(self):
        op = nn.Conv2d(2, 2, 1, groups=2, bias=False)
        with torch.no_grad():
            op.weight.copy_(torch.tensor([0.72, -0.32]).view_as(op.weight))
        q = LearnableW4(op, torch.ones(2), torch.tensor([0.2, 0.1]))
        initial = q.pack()["weight_codes"]
        with torch.no_grad():
            q.log_multiplier.copy_(torch.tensor([1.6, 1.0]).log())
        state = q.pack()
        self.assertEqual(initial.flatten().tolist(), [4, -3])
        self.assertEqual(state["weight_codes"].flatten().tolist(), [2, -3])
        torch.testing.assert_close(
            q(), state["weight_codes"] * state["weight_scale"][:, None, None, None]
        )
        q().sum().backward()
        self.assertTrue((q.log_multiplier.grad != 0).all())
        self.assertIsNone(op.weight.grad)

    def test_optimization_step_defaults_and_overrides(self):
        for phase, flag, field in (
            ("calibrate", "--steps", "steps"),
            ("reconstruct", "--block-steps", "block_steps"),
        ):
            for extra, expected in (([], 1000), ([flag, "2"], 2)):
                argv = ["run.py", phase, "--model", "faster_rcnn", "--output", "test", *extra]
                with self.subTest(phase=phase, extra=extra), patch.object(sys, "argv", argv):
                    if phase == "reconstruct":
                        argv.extend(["--source-run", "layerwise"])
                    self.assertEqual(getattr(run.parse_args(), field), expected)

    def test_adamw_default_steps_and_static_layer_replay(self):
        op = nn.Conv2d(4, 6, 3, padding=1, groups=2)
        x = torch.randn(1, 4, 7, 7)
        y = op(x)
        original = copy.deepcopy(op.state_dict())
        bank = InlierBank(op, 128, 1)
        bank.add(x, y, torch.randn_like(y), GaussianInliers())
        updates = []

        class CountAdamW(torch.optim.AdamW):
            def step(self, *args, **kwargs):
                updates.append(
                    sum(p.numel() for group in self.param_groups for p in group["params"])
                )
                return super().step(*args, **kwargs)

        with patch.object(torch.optim, "AdamW", CountAdamW):
            state, report = calibrate_layer(
                op,
                bank,
                alphas=[0.0, 0.5, 1.0],
                steps=run.DEFAULT_ADAMW_STEPS,
                batch=16,
                lr=0.01,
                seed=1,
            )
        self.assertEqual(updates, [1 + op.out_channels] * run.DEFAULT_ADAMW_STEPS)
        self.assertEqual(state["activation_scale"].shape, torch.Size([]))
        self.assertEqual(state["zero_point"].shape, torch.Size([]))
        self.assertGreater(float(state["activation_scale"]), 0.0)
        lo = (bank.low / state["smooth"]).amin().clamp_max(0)
        hi = (bank.high / state["smooth"]).amax().clamp_min(0)
        expected_zero = int((-lo / ((hi - lo) / 15).clamp_min(1e-8)).round().clamp(0, 15))
        self.assertEqual(int(state["zero_point"]), expected_zero)
        self.assertEqual(report["initial_zero"], report["final_zero"])
        for key, tensor in op.state_dict().items():
            torch.testing.assert_close(tensor, original[key])
        pred = W4A4Conv(copy.deepcopy(op), state)(x)
        smoothed = x / state["smooth"].reshape(1, -1, 1, 1)
        a_step, zero = state["activation_scale"], int(state["zero_point"])
        quantized = ((smoothed / a_step).round().add(zero).clamp(0, 15) - zero) * a_step
        weight = state["weight_codes"].float() * state["weight_scale"][:, None, None, None]
        torch.testing.assert_close(pred, F.conv2d(quantized, weight, op.bias, padding=1, groups=2))
        self.assertEqual(report["adamw_steps"], run.DEFAULT_ADAMW_STEPS)

    def test_a16_trains_w4_scale_and_replays_without_a4(self):
        op = nn.Conv2d(4, 6, 3, padding=1, stride=2, groups=2)
        x = torch.randn(1, 4, 41, 43)
        y = op(x)
        gradient = torch.randn_like(y)
        sites = select_maps(gradient, y, GaussianInliers(), Counter())[0]
        bank = InlierBank(op, 4096, 1005)
        bank.add(x, y, gradient, GaussianInliers())
        alphas = [0.0, 0.5, 1.0]
        with (
            patch("Detector2D.w4a4.quantization.a4", side_effect=AssertionError("A4 called")),
            patch(
                "Detector2D.w4a4.quantization.activation_parameters",
                side_effect=AssertionError("A4 initialized"),
            ),
        ):
            state, report = calibrate_layer(
                op,
                bank,
                alphas=alphas,
                steps=80,
                batch=8,
                lr=0.01,
                seed=1005,
                activation_bits=16,
            )
            pred = W4A16Conv(copy.deepcopy(op), state)(x)
        self.assertEqual(state["activation_bits"], 16)
        self.assertNotIn("activation_scale", state)
        self.assertNotIn("zero_point", state)
        self.assertEqual(report["adamw_steps"], 80)
        errors = []
        for alpha in alphas:
            scale = smooth_scale(op, torch.maximum(bank.low.abs(), bank.high.abs()), alpha)
            codes, step = w4_parameters(op, scale)
            expected = F.conv2d(
                (x / scale[:, None, None]).half().float(),
                codes.float() * step[:, None, None, None],
                op.bias,
                stride=2,
                padding=1,
                groups=2,
            )
            errors.append((expected - y).flatten(2)[:, :, sites].square().mean().item())
        best = errors.index(min(errors))
        self.assertEqual(report["alpha"], alphas[best])
        self.assertAlmostEqual(report["initial_mse"], errors[best], places=6)
        actual_error = (pred - y).flatten(2)[:, :, sites].square().mean().item()
        self.assertAlmostEqual(report["final_mse"], actual_error, places=6)
        scaled = (
            op.weight.reshape(2, 3, 2, 3, 3) * state["smooth"].reshape(2, 1, 2, 1, 1)
        ).reshape_as(op.weight)
        expected_codes = (
            (scaled / state["weight_scale"][:, None, None, None])
            .round()
            .clamp(-7, 7)
            .to(torch.int8)
        )
        torch.testing.assert_close(state["weight_codes"], expected_codes)
        self.assertFalse(torch.equal(state["weight_scale"], w4_parameters(op, state["smooth"])[1]))


class DetectorTests(unittest.TestCase):
    def test_fp16_endpoints_use_original_weights_and_inputs(self):
        torch.manual_seed(123)
        for op, x in (
            (nn.Conv2d(3, 8, 3, stride=2), torch.randn(1, 3, 9, 9)),
            (nn.Linear(32, 17), torch.randn(4, 32)),
        ):
            ref = copy.deepcopy(op).half().float()
            layer = FP16Layer(op)
            self.assertEqual(layer.op.weight.dtype, torch.float16)
            self.assertEqual(layer.op.bias.dtype, torch.float16)
            self.assertFalse(hasattr(layer, "smooth"))
            with patch("Detector2D.w4a4.quantization.a4", side_effect=AssertionError("A4 called")):
                torch.testing.assert_close(
                    layer(x), ref(x.half().float()).half().float(), rtol=0, atol=0
                )

    def test_old_checkpoint_keeps_original_all_a4_policy(self):
        model = SyntheticDetector().eval()
        layers = {}
        for name, op in checkpoints.quantized_layers(model).items():
            scale = torch.ones(op.in_channels)
            codes, step = w4_parameters(op, scale)
            layers[name] = {
                "weight_codes": codes,
                "weight_scale": step,
                "smooth": scale,
                "activation_scale": torch.tensor(0.02),
                "zero_point": torch.tensor(7),
            }
        checkpoint = {
            "format": checkpoints.LEGACY_FORMAT,
            "settings": {"model": "faster_rcnn", "fp_state_sha256": "fp"},
            "layers": layers,
        }
        self.assertEqual(checkpoints.install(model, checkpoint, "faster_rcnn", "fp"), "W4A4")
        self.assertTrue(all(isinstance(model.get_submodule(name), W4A4Conv) for name in layers))

    def test_inplace_relu_does_not_corrupt_fp_targets(self):
        op = nn.Conv2d(1, 2, 1, bias=False)
        with torch.no_grad():
            op.weight.copy_(torch.tensor([1.0, -1.0]).reshape_as(op.weight))
        image = torch.arange(1.0, 17.0).reshape(1, 1, 4, 4)
        bank = InlierBank(op, 0, 1)

        def objective(model, image, *_):
            return model(image).relu_().flatten(2)[:, :, :2].sum()

        with patch.object(run.detector, "objective", objective):
            calibration.collect_image(op, {op: bank}, image, {}, "retinanet", GaussianInliers())
        patches, targets = bank.training_pairs()
        self.assertEqual(bank.count, 2)
        torch.testing.assert_close(targets, patch_outputs(patches, op.weight, op.bias, op.groups))
        self.assertTrue((targets < 0).any())

    def test_calibration_and_checkpoint_install_for_both_model_adapters(self):
        old_core = sys.modules.get("mmdet.core")
        sys.modules["mmdet.core"] = SimpleNamespace(bbox2roi=lambda p: p[0])
        if old_core is None:
            self.addCleanup(sys.modules.pop, "mmdet.core")
        else:
            self.addCleanup(sys.modules.__setitem__, "mmdet.core", old_core)
        for name in ("faster_rcnn", "retinanet"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                model = SyntheticDetector(regnet=(name == "retinanet")).eval().requires_grad_(False)
                torch.manual_seed(88)
                state_before = copy.deepcopy(model.state_dict())
                images = [torch.randn(1, 3, 40, 44) for _ in range(2)]

                class Dataset(list):
                    ids = (41, 55)

                args = SimpleNamespace(
                    model=name,
                    seed=1005,
                    output=Path(tmp),
                    samples=2,
                    steps=2,
                    inlier_threshold=0.9,
                    lr=0.01,
                    patch_capacity=32,
                    patch_batch=4,
                    layers_per_pass=2,
                    reference_settings=None,
                )
                with (
                    patch.object(
                        run.detector,
                        "objective",
                        lambda m, x, *_: m.extract_feat(x)[0].square().mean(),
                    ),
                    patch.object(
                        run.detector,
                        "prepare_sample",
                        lambda ds, i, norm, grad: (ds[i].requires_grad_(grad), {}),
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    run.calibrate(model, Dataset(images), {}, "fp", args)
                for key, tensor in model.state_dict().items():
                    torch.testing.assert_close(tensor, state_before[key])
                checkpoint = torch.load(
                    Path(tmp) / "quantized.pt", map_location="cpu", weights_only=True
                )
                a16 = {
                    "backbone.layer1.0.downsample.0",
                    "backbone.layer2.0.downsample.0",
                    "backbone.layer2.0.conv2",
                }
                if name == "retinanet":
                    a16.add("backbone.layer1.0.conv2")
                    a16.add("neck.1")
                fp16 = {"backbone.conv1", *checkpoints.OUTPUT_PREDICTORS[name]}
                profile = checkpoint["settings"]["precision_by_layer"]
                self.assertEqual({k for k, p in profile.items() if p == "FP16"}, fp16)
                self.assertFalse(fp16 & checkpoint["layers"].keys())
                bits = checkpoint["settings"]["activation_bits_by_layer"]
                self.assertEqual({k for k, value in bits.items() if value == 16}, a16)
                self.assertEqual(bits["neck.0"], 4)
                self.assertEqual(bits["backbone.layer1.0.conv3"], 4)
                with self.assertRaises(ValueError):
                    checkpoints.install(model, checkpoint, name, "different")
                with (
                    patch.dict(bits, {"neck.0": 16}),
                    self.assertRaisesRegex(ValueError, "precision map"),
                ):
                    checkpoints.install(model, checkpoint, name, "fp")
                self.assertEqual(
                    checkpoints.install(model, checkpoint, name, "fp"), checkpoints.MIXED_BITS
                )
                for layer_name, precision in bits.items():
                    self.assertIsInstance(
                        model.get_submodule(layer_name), W4A16Conv if precision == 16 else W4A4Conv
                    )
                for layer_name in fp16:
                    mod = model.get_submodule(layer_name)
                    self.assertIsInstance(mod, FP16Layer)
                    torch.testing.assert_close(
                        mod.op.weight, state_before[layer_name + ".weight"].half(), rtol=0, atol=0
                    )
                features = model.extract_feat(images[0])
                self.assertTrue(torch.isfinite(features[0]).all())
                if name == "retinanet":
                    cls, reg = model.bbox_head(features)
                    self.assertTrue(torch.isfinite(cls[0]).all() and torch.isfinite(reg[0]).all())
                else:
                    pred = model.roi_head._bbox_forward(features, None)
                    self.assertTrue(all(torch.isfinite(x).all() for x in pred.values()))


if __name__ == "__main__":
    unittest.main()
