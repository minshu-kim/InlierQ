import contextlib
import copy
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from Detector2D.w4a16.core import AWQConv, InlierPatchStatistics, affine, search_grids


class TestMath(unittest.TestCase):
    def test_exact_selected_conv_error(self):
        for groups in (1, 2):
            torch.manual_seed(10)
            op = nn.Conv2d(4, 6, 3, padding=1, groups=groups)
            x = torch.randn(1, 4, 5, 5)
            y = op(x)
            g = torch.randn_like(y)
            st = InlierPatchStatistics(op)
            st.add(x, y, g, 0.1)
            delta = torch.randn_like(op.weight)
            idx = torch.argsort(g.abs().sum(1).flatten(), descending=True, stable=True)[:3]
            error = (
                F.conv2d(x, delta, None, padding=1, groups=groups)
                .flatten(2)[0, :, idx]
                .square()
                .mean(1)
            )
            torch.testing.assert_close(st.error(delta), error, atol=1e-4, rtol=1e-5)
            weight, scale, report = st.search(2, 3)
            wrapper = AWQConv(op, weight, scale)
            torch.testing.assert_close(
                wrapper(x),
                F.conv2d(x / scale.reshape(1, -1, 1, 1), weight, op.bias, padding=1, groups=groups),
            )
            self.assertEqual(report["selected_rows"], 3)

    def test_affine_grid_and_tail(self):
        w = torch.randn(3, 129)
        q = affine(w)
        self.assertEqual(w.shape, q.shape)
        self.assertTrue(torch.isfinite(q).all())
        torch.testing.assert_close(affine(torch.zeros(2, 129)), torch.zeros(2, 129))

    def test_unselected_outputs_do_not_affect_statistics(self):
        op = nn.Conv2d(2, 2, 1)
        x = torch.randn(1, 2, 4, 4)
        y = op(x)
        g = torch.zeros_like(y)
        g[:, :, 0, 0] = 10
        g[:, :, 0, 1] = 9
        a = InlierPatchStatistics(op)
        a.add(x, y, g, 0.1)
        changed = x.clone()
        changed[:, :, 1:, :] *= 100
        b = InlierPatchStatistics(op)
        b.add(changed, op(changed), g, 0.1)
        torch.testing.assert_close(a.gram, b.gram)
        torch.testing.assert_close(a.total, b.total)


class TestInlierAWQ(unittest.TestCase):
    def test_inlier_selection_defaults_to_top_5_percent(self):
        from Detector2D.w4a16.run import collect_stats

        op = nn.Conv2d(1, 1, 1)
        image = torch.arange(41.0).reshape(1, 1, 1, 41)

        def ranked_loss(model, inputs, meta, kind):
            return (model(inputs) * inputs).sum()

        with patch("Detector2D.w4a16.run.objective", ranked_loss):
            selected = InlierPatchStatistics(op)
            collect_stats(op, op, "conv", selected, image, {}, "faster_rcnn")
            self.assertEqual(selected.count, 3)
            torch.testing.assert_close(selected.total, image.flatten()[-3:].sum().reshape(1))
            previous = InlierPatchStatistics(op)
            collect_stats(op, op, "conv", previous, image, {}, "faster_rcnn", 0.1)
            self.assertEqual(previous.count, 5)

    def test_default_search_uses_official_awq_candidates(self):
        op = nn.Conv2d(3, 2, 1)
        inputs = torch.randn(1, 3, 4, 4)
        stats = InlierPatchStatistics(op)
        stats.add(inputs, op(inputs), torch.ones_like(op(inputs)), 1.0)
        grid = search_grids()
        torch.testing.assert_close(
            grid["alpha"], torch.tensor([i / 20 for i in range(20)]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            grid["clip"], torch.tensor([1 - i / 20 for i in range(10)]), rtol=0, atol=0
        )
        with patch.object(stats, "error", wraps=stats.error) as errors:
            stats.search(group_size=2)
        # Two weight groups per output, plus one evaluation of the initial clip error.
        self.assertEqual(errors.call_count, 20 + 1 + 2 * 10)

    def test_all_site_error_and_scale_statistics(self):
        torch.manual_seed(21)
        op = nn.Conv2d(4, 6, 3, groups=2, padding=1)
        x = torch.randn(2, 4, 23, 25)
        y = op(x)
        stats = InlierPatchStatistics(op)
        stats.add(x, y, torch.ones_like(y), 1.0)
        self.assertEqual(stats.count, 2 * 23 * 25)
        delta = torch.randn_like(op.weight)
        expected = F.conv2d(x, delta, groups=2, padding=1).square().mean((0, 2, 3))
        torch.testing.assert_close(stats.error(delta), expected)
        patches = F.unfold(x, 3, padding=1).reshape(2, 4, 9, -1)
        torch.testing.assert_close(stats.total / stats.count, patches.abs().mean((0, 2, 3)))

    def test_existing_reference_plan_replays_image_ids(self):
        from Detector2D.detector_common import matching_indices

        ref = {"model": "faster_rcnn", "fp_state_sha256": "fp", "image_ids": [42, 11]}
        self.assertEqual(matching_indices([11, 22, 42], ref, "faster_rcnn", "fp"), [2, 0])
        with self.assertRaises(ValueError):
            matching_indices([11], ref, "faster_rcnn", "fp")
        with self.assertRaises(ValueError):
            matching_indices([11, 22, 42], ref, "faster_rcnn", "other")

    def test_group_size_controls_search_and_final_weights_including_tail(self):
        op = nn.Conv2d(129, 1, 1, bias=False)
        with torch.no_grad():
            op.weight.flatten()[:64] = 1.0
            op.weight.flatten()[64:128] = 100.0
            op.weight.flatten()[128] = 0.5
        x = torch.eye(129).reshape(1, 129, 1, 129)
        stats = InlierPatchStatistics(op)
        stats.add(x, op(x), torch.ones_like(op(x)), 1.0)
        for group_size in (64, 128):
            weight, scale, report = stats.search(2, 3, group_size)
            actual = weight / scale.reshape(1, -1, 1, 1)
            self.assertEqual(report["group_size"], group_size)
            torch.testing.assert_close(actual.flatten()[-1], op.weight.flatten()[-1])
            if group_size == 64:
                torch.testing.assert_close(actual, op.weight)
            else:
                torch.testing.assert_close(actual.flatten()[:64], torch.zeros(64))
            torch.testing.assert_close(
                stats.error(actual - op.weight).mean(), torch.tensor(report["mse"])
            )


class TestCheckpointReplay(unittest.TestCase):
    def test_calibrate_and_reload_both_detectors(self):
        from Detector2D.w4a16 import run
        from tests.detectors import SyntheticDetector

        class Images(list):
            ids = (900, 105)

        torch.manual_seed(908)
        dataset = Images([torch.randn(1, 3, 32, 36) for _ in range(2)])

        def sample(dataset, index, norm, grad):
            return dataset[index].clone().requires_grad_(grad), {}

        for name in ("faster_rcnn", "retinanet"):
            with self.subTest(model=name), tempfile.TemporaryDirectory() as folder:
                teacher = SyntheticDetector(regnet=name == "retinanet").eval().requires_grad_(False)
                student = copy.deepcopy(teacher)
                args = SimpleNamespace(
                    model=name,
                    reference_settings=None,
                    samples=2,
                    seed=1005,
                    inlier_ratio=0.05,
                    group_size=64,
                    alpha_steps=2,
                    clip_steps=2,
                )
                output = Path(folder)
                with (
                    patch.object(run, "prepare_sample", sample),
                    patch.dict(
                        sys.modules,
                        {"mmdet.core": SimpleNamespace(bbox2roi=lambda proposals: proposals[0])},
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    run.calibrate(teacher, dataset, {}, args, output, "fp")
                saved = output / "quantized.pt"
                plan = run.load_quantized_layers(student, saved, name, "fp")
                self.assertEqual(set(plan["image_ids"]), set(dataset.ids))
                self.assertEqual(
                    (plan["method"], plan["keep"], plan["group_size"]), ("inlierq", 0.05, 64)
                )
                self.assertIsInstance(student.backbone.conv1, AWQConv)
                self.assertIsInstance(teacher.backbone.conv1, nn.Conv2d)
                self.assertTrue(torch.isfinite(student.extract_feat(dataset[0])[0]).all())
                with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                    run.load_quantized_layers(copy.deepcopy(teacher), saved, name, "other")


if __name__ == "__main__":
    unittest.main()
