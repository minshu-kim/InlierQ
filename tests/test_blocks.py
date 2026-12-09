"""Tests for block boundaries, sequential inputs, parameter updates and checkpoint replay."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from Detector2D.w4a4 import block_reconstruction as br
from Detector2D.w4a4 import checkpoints, run
from Detector2D.w4a4.block_data import BlockCache, student_inputs, teacher_targets
from Detector2D.w4a4.quantization import W4A4Conv, W4A16Conv, w4_parameters
from Detector2D.w4a4.selection import GaussianInliers
from tests.detectors import PyramidDetector, objective


def packed(model, name, version=checkpoints.FORMAT):
    profile = checkpoints.layer_precisions(model, name, fpn_a16=version == checkpoints.V5_FORMAT)
    bits = checkpoints.w4_activation_bits(profile)
    settings = {
        "format": version,
        "model": name,
        "fp_state_sha256": "fp",
        "seed": 1005,
        "inlier_selection": run.GaussianInliers().settings(),
        "image_ids": [51, 24],
        "precision_by_layer": profile,
        "activation_bits_by_layer": bits,
    }
    states = {}
    for n, b in bits.items():
        conv = model.get_submodule(n)
        smooth = torch.ones(conv.in_channels)
        codes, scale = w4_parameters(conv, smooth)
        states[n] = {
            "smooth": smooth,
            "weight_codes": codes,
            "weight_scale": scale,
            "activation_bits": b,
        }
        if b == 4:
            states[n].update(
                activation_scale=torch.tensor(0.05), zero_point=torch.tensor(6, dtype=torch.int32)
            )
    return {"format": version, "settings": settings, "layers": states}


class BlockTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(74)

    def test_fpn_precision_and_legacy_checkpoint_replay(self):
        for name in ("faster_rcnn", "retinanet"):
            for version in (
                checkpoints.V3_FORMAT,
                checkpoints.V4_FORMAT,
                checkpoints.V5_FORMAT,
                checkpoints.FORMAT,
            ):
                with self.subTest(name=name, version=version):
                    model = PyramidDetector(name).eval()
                    checkpoint = packed(model, name, version)
                    if version == checkpoints.V3_FORMAT:
                        checkpoint["settings"].pop("inlier_selection")
                        checkpoint["settings"]["keep"] = 0.05
                    label = checkpoints.install(model, checkpoint, name, "fp")
                    expected = W4A16Conv if version == checkpoints.V5_FORMAT else W4A4Conv
                    self.assertEqual(
                        label,
                        checkpoints.V5_BITS
                        if version == checkpoints.V5_FORMAT
                        else checkpoints.MIXED_BITS,
                    )
                    for path in (
                        "neck.lateral_convs.0.conv",
                        "neck.lateral_convs.1.conv",
                        "neck.fpn_convs.0.conv",
                    ):
                        self.assertIsInstance(model.get_submodule(path), expected)
                    self.assertIsInstance(model.get_submodule("neck.fpn_convs.1.conv"), W4A16Conv)
                    self.assertIsInstance(model.get_submodule("backbone.layer1.0.conv1"), W4A4Conv)

    def test_teacher_selects_gmm_inliers_per_level_and_ignores_unused(self):
        model = PyramidDetector("retinanet").eval().requires_grad_(False)
        x = torch.randn(1, 3, 23, 27)

        def two_site_loss(m, image, *_):
            level = m.extract_feat(image)[0]
            return level.flatten(2)[:, :, [0, 2]].sum()

        with patch.object(run.detector, "objective", two_site_loss):
            targets, ignored = teacher_targets(
                model, model.neck, x, {}, "retinanet", GaussianInliers()
            )
        self.assertEqual((len(targets), ignored), (1, 2))
        level = model.extract_feat(x)[0]
        sites = torch.tensor([0, 2])
        torch.testing.assert_close(targets[0]["sites"], sites)
        torch.testing.assert_close(targets[0]["values"], level[0].flatten(1)[:, sites])

    def test_prefix_and_disk_cache_replay_nested_inputs(self):
        model = PyramidDetector("faster_rcnn").eval()
        src = packed(model, "faster_rcnn")
        student = copy.deepcopy(model)
        checkpoints.install(student, src, "faster_rcnn", "fp")
        x = torch.randn(1, 3, 29, 35)
        prefix = student_inputs(student, student.neck, x)
        self.assertEqual(len(prefix[0]), 2)
        for a, b in zip(student.neck(*prefix), student.extract_feat(x)):
            torch.testing.assert_close(a, b)
        with tempfile.TemporaryDirectory() as folder:
            with BlockCache(Path(folder)) as cache:
                cache.append(prefix, [{"level": 0}])
                reread, targets = cache[0]
                torch.testing.assert_close(reread, prefix)
                self.assertEqual(targets, [{"level": 0}])
            self.assertFalse(list(Path(folder).iterdir()))

    def test_joint_fit_changes_parameters_and_rejects_worse_candidate(self):
        class Pair(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.Sequential()
                for _ in range(2):
                    op = nn.Conv2d(1, 1, 1, bias=False)
                    self.layers.append(
                        W4A4Conv(
                            op,
                            {
                                "smooth": torch.ones(1),
                                "weight_codes": torch.ones_like(op.weight, dtype=torch.int8),
                                "weight_scale": torch.ones(1),
                                "zero_point": torch.tensor(0, dtype=torch.int32),
                                "activation_scale": torch.tensor(0.02),
                            },
                        )
                    )

            def forward(self, x):
                return x + self.layers(x)

        student = nn.Module()
        student.block = Pair().requires_grad_(False)
        x = torch.linspace(0, 1, 40).reshape(1, 1, 1, 40)
        names = ["block.layers.0", "block.layers.1"]
        teacher = copy.deepcopy(student)
        states = {}
        for n in names:
            base = student.get_submodule(n)
            br.replace(teacher, n, copy.deepcopy(base.op))
            states[n] = {
                "weight_codes": torch.ones_like(base.op.weight, dtype=torch.int8),
                "weight_scale": torch.ones(1),
                "activation_scale": base.activation_scale.clone(),
                "smooth": base.smooth.clone(),
                "zero_point": base.zero_point.clone(),
            }
        with BlockCache() as cache, contextlib.redirect_stdout(io.StringIO()):
            cache.append(
                (x,),
                [
                    {
                        "level": 0,
                        "shape": list(x.shape),
                        "sites": torch.arange(40),
                        "values": 2 * x[0].flatten(1),
                    }
                ],
            )
            report = br.fit_block(
                student,
                "block",
                names,
                cache,
                teacher=teacher,
                states=states,
                steps=80,
                lr=0.04,
                seed=2,
            )
            self.assertTrue(report["accepted"])
            self.assertEqual(report["adamw_steps"], 80)
            self.assertTrue(
                all(
                    not torch.equal(student.get_submodule(n).activation_scale, torch.tensor(0.02))
                    for n in names
                )
            )
            prior = copy.deepcopy(student.state_dict())
            prior_packed = copy.deepcopy(states)
            with patch.object(br, "cache_error", side_effect=[1.0, 2.0]):
                rejected = br.fit_block(
                    student,
                    "block",
                    names,
                    cache,
                    teacher=teacher,
                    states=states,
                    steps=2,
                    lr=0.04,
                    seed=2,
                )
            self.assertFalse(rejected["accepted"])
            for key, val in student.state_dict().items():
                torch.testing.assert_close(val, prior[key], rtol=0, atol=0)
            torch.testing.assert_close(states, prior_packed, rtol=0, atol=0)

    def test_weight_only_block_learns_scale_and_exports_matching_kernel(self):
        teacher, student = nn.Module(), nn.Module()
        teacher.block = nn.Sequential(nn.Conv2d(1, 1, 1, bias=False))
        with torch.no_grad():
            teacher.block[0].weight.fill_(0.85)
        name = "block.0"
        states = {
            name: {
                "weight_codes": torch.ones(1, 1, 1, 1, dtype=torch.int8),
                "weight_scale": torch.ones(1),
                "smooth": torch.ones(1),
            }
        }
        student.block = nn.Sequential(
            W4A16Conv(copy.deepcopy(teacher.block[0]), states[name])
        ).requires_grad_(False)
        x = torch.ones(1, 1, 2, 2)
        with BlockCache() as cache, contextlib.redirect_stdout(io.StringIO()):
            cache.append(
                (x,),
                [
                    {
                        "level": 0,
                        "shape": list(x.shape),
                        "sites": torch.arange(4),
                        "values": teacher.block(x).detach()[0].flatten(1),
                    }
                ],
            )
            report = br.fit_block(
                student,
                "block",
                [name],
                cache,
                teacher=teacher,
                states=states,
                steps=50,
                lr=0.01,
                seed=0,
            )
        self.assertTrue(report["accepted"])
        self.assertLess(float(states[name]["weight_scale"]), 1.0)
        self.assertNotIn("activation_scale", states[name])
        fresh = W4A16Conv(copy.deepcopy(teacher.block[0]), states[name])
        torch.testing.assert_close(fresh(x), student.block(x), rtol=0, atol=0)

    def test_reconstruction_for_both_detectors_preserves_precision_and_reloads(self):
        for name in ("faster_rcnn", "retinanet"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                teacher = PyramidDetector(name).eval().requires_grad_(False)
                before = copy.deepcopy(teacher.state_dict())
                source = packed(teacher, name)
                baseline = copy.deepcopy(source)
                student = copy.deepcopy(teacher)
                checkpoints.install(student, source, name, "fp")

                class Images(list):
                    ids = (24, 51, 64)

                images = Images([torch.randn(1, 3, 25 + i, 31) for i in range(3)])
                args = SimpleNamespace(
                    model=name,
                    output=Path(folder),
                    source_run=Path(folder) / "baseline",
                    cache_dir=None,
                    block_steps=3,
                    block_lr=0.001,
                )
                calls = []

                def prepare(dataset, i, norm, grad, calls=calls):
                    calls.append(dataset.ids[i])
                    return dataset[i], {}

                with (
                    patch.object(run.detector, "prepare_sample", prepare),
                    patch.object(run.detector, "objective", objective),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    br.reconstruct(teacher, student, source, images, {}, "fp", args)
                final = torch.load(
                    args.output / "quantized.pt", map_location="cpu", weights_only=True
                )
                reports = json.loads((args.output / "block_report.json").read_text())
                self.assertEqual(
                    [r["block"] for r in reports],
                    ["backbone.layer1.0", "backbone.layer2.0", "neck"],
                )
                self.assertEqual(calls, [51, 24] * 3)
                self.assertTrue(
                    all(
                        r["adamw_steps"] == 3 and r["retained_mse"] <= r["initial_mse"]
                        for r in reports
                    )
                )
                self.assertGreater(reports[-1]["selection_audit"]["selected_fraction"], 0)
                for n, state in source["layers"].items():
                    for key, value in state.items():
                        torch.testing.assert_close(
                            value, baseline["layers"][n][key], rtol=0, atol=0
                        )
                        if key not in ("activation_scale", "weight_scale", "weight_codes"):
                            torch.testing.assert_close(
                                value, final["layers"][n][key], rtol=0, atol=0
                            )
                    saved = final["layers"][n]
                    op = teacher.get_submodule(n)
                    factors = saved["smooth"].reshape(op.groups, 1, -1, 1, 1)
                    reference = (
                        op.weight.reshape(op.groups, -1, *op.weight.shape[1:]) * factors
                    ).reshape_as(op.weight)
                    expected = (
                        (reference / saved["weight_scale"][:, None, None, None])
                        .round()
                        .clamp(-7, 7)
                        .to(torch.int8)
                    )
                    torch.testing.assert_close(saved["weight_codes"], expected)
                self.assertEqual(
                    {n for row in reports for n in row["layers"]}, set(source["layers"])
                )
                for key, value in teacher.state_dict().items():
                    torch.testing.assert_close(value, before[key], rtol=0, atol=0)
                fresh = copy.deepcopy(teacher)
                self.assertEqual(
                    checkpoints.install(fresh, final, name, "fp"), checkpoints.MIXED_BITS
                )
                torch.testing.assert_close(
                    fresh.extract_feat(images[0]), student.extract_feat(images[0]), rtol=0, atol=0
                )

    def test_cli_reconstruct_then_eval_reads_train_then_val(self):
        name = "faster_rcnn"
        template = PyramidDetector(name).eval().requires_grad_(False)
        splits = []

        class Dataset:
            ids = (24, 51)

            def __init__(self, folder, annotations):
                splits.append(Path(folder).name)

        x = torch.randn(1, 3, 28, 31)
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            old, new = root / "source", root / "result"
            old.mkdir()
            source = packed(template, name)
            torch.save(source, old / "quantized.pt")
            prior_bytes = (old / "quantized.pt").read_bytes()
            run.detector.write_json(old / "settings.json", source["settings"])
            for key, stub in {
                "torchvision.datasets": SimpleNamespace(CocoDetection=Dataset),
                "mmcv.runner": SimpleNamespace(wrap_fp16_model=lambda mdl: None),
                "mmdet.core": SimpleNamespace(bbox2roi=lambda p: p[0]),
            }.items():
                previous = sys.modules.get(key)
                if previous is None:
                    stack.callback(sys.modules.pop, key)
                else:
                    stack.callback(sys.modules.__setitem__, key, previous)
                sys.modules[key] = stub
            stack.enter_context(
                patch.object(
                    run.detector, "load_detector", lambda a: (copy.deepcopy(template), {}, "fp")
                )
            )
            stack.enter_context(
                patch.object(run.detector, "prepare_sample", lambda *a, **kw: (x, {}))
            )
            # The toy ROI head uses global averaging and has constant spatial gradients.
            stack.enter_context(patch.object(run.detector, "objective", objective))
            stack.enter_context(
                patch.object(
                    run.detector,
                    "coco_scores",
                    return_value={"AP": 12.34, "AP50": 20.0, "AP75": 10.0},
                )
            )
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            common = ["--data", str(root / "data"), "--model", name, "--output", str(new)]
            for argv in (
                ["run", "reconstruct", *common, "--source-run", str(old), "--block-steps", "2"],
                ["run", "eval", *common],
            ):
                with patch.object(sys, "argv", argv):
                    run.main()
            self.assertEqual(splits, ["train2017", "val2017"])
            self.assertEqual(
                json.loads((new / "w4a4_metrics.json").read_text())["method"],
                "inlierq-smooth-block",
            )
            self.assertEqual(prior_bytes, (old / "quantized.pt").read_bytes())


if __name__ == "__main__":
    unittest.main()
