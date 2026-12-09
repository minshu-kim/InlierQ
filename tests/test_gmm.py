"""Tests for EM posteriors, variable-size masks, and cross-stage selection."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch

import torch
from torch import nn

from Detector2D.w4a4 import checkpoints, run
from Detector2D.w4a4.block_data import teacher_targets
from Detector2D.w4a4.inliers import InlierBank
from Detector2D.w4a4.quantization import FIXED_ZERO_POINT, WEIGHT_SCALE_POLICY
from Detector2D.w4a4.selection import GaussianInliers, fit_posterior, select_maps
from tests.detectors import PyramidDetector, objective


class GMMTests(unittest.TestCase):
    def test_posterior_matches_bayes_with_learned_priors(self):
        rng = torch.Generator().manual_seed(41)
        x = torch.cat(
            [
                torch.randn(6000, generator=rng) * 0.3 + 2,
                torch.randn(1500, generator=rng) * 0.5 + 4.1,
            ]
        ).double()
        p, status = fit_posterior(x)
        self.assertEqual(status, "converged")
        # Recover the fitted Gaussians from their responsibilities, in the original units.
        r = torch.stack([1 - p, p])
        means = (r @ x) / r.sum(1)
        self.assertGreater(float(means[1]), float(means[0]))
        std = ((r * (x - means[:, None]).square()).sum(1) / r.sum(1)).sqrt()
        logp = torch.distributions.Normal(means[:, None], std[:, None]).log_prob(x)
        reference = (logp + r.mean(1).log()[:, None]).softmax(dim=0)[1]
        torch.testing.assert_close(p, reference, rtol=0, atol=0.004)
        self.assertAlmostEqual(p.mean().item(), 0.2, delta=0.01)
        perm = torch.randperm(len(x), generator=rng)
        scaled, _ = fit_posterior(1e-12 * x[perm])
        torch.testing.assert_close(scaled, p[perm])

    def test_threshold_and_ragged_selection_for_patches_and_block_targets(self):
        rule = GaussianInliers()
        # Two channels have opposite signs; the score uses the sum of magnitudes.
        x = torch.arange(40.0).reshape(2, 1, 4, 5)
        saliency = torch.ones_like(x)
        saliency[0].flatten()[[2, 7, 18]] = 9
        saliency[1].flatten()[10:] = 9
        grad = torch.cat([saliency, -saliency], dim=1)
        conv = nn.Conv2d(1, 2, 1)
        bank = InlierBank(conv, 0, 1)
        bank.add(x, conv(x), grad, rule)
        self.assertEqual(bank.count, 13)
        self.assertEqual(bank.audit["total_sites"], 40)
        patches, _ = bank.training_pairs()
        self.assertEqual(patches.flatten().tolist(), [2, 7, 18, *range(30, 40)])
        expected = [2, 7, 18]
        with patch.object(run.detector, "objective", lambda m, im, *_: (m(im) * grad[:1]).sum()):
            targets, skipped = teacher_targets(conv, conv, x[:1], {}, "retinanet", rule)
        self.assertEqual(skipped, 0)
        self.assertEqual(targets[0]["sites"].tolist(), expected)
        # Increasing the posterior threshold cannot add any sites.
        grad = torch.linspace(0, 4, 200).reshape(1, 1, 10, 20)
        p, _ = fit_posterior(grad)
        for tau in (0.5, 0.9, 0.99999999):
            selected = select_maps(grad, grad, GaussianInliers(tau), Counter())[0]
            torch.testing.assert_close(selected, torch.where(p >= tau)[0])
        self.assertGreater(int((p >= 0.5).sum()), int((p >= 0.9).sum()))
        self.assertFalse((p >= 0.99999999).any())

    def test_degenerate_missing_and_nonfinite_maps(self):
        audit = Counter()
        for grad in (torch.zeros(1, 2, 3, 4), torch.ones(1, 2, 3, 4), None):
            sites = select_maps(grad, torch.empty(1, 2, 3, 4), GaussianInliers(), audit)[0]
            self.assertEqual(sites.numel(), 0)
        self.assertEqual(
            (audit["total_sites"], audit["degenerate_maps"], audit["unused_maps"]), (36, 2, 1)
        )
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            fit_posterior(torch.tensor([0.0, float("nan")]))
        for tau in (0, float("nan"), 1.1):
            with self.assertRaises(ValueError):
                GaussianInliers(tau)

    def test_both_models_calibrate_and_record_default_gmm(self):
        torch.manual_seed(40)

        class Dataset(list):
            ids = (42, 77)

        dataset = Dataset([torch.randn(1, 3, 40, 44) for _ in range(2)])
        for name in ("faster_rcnn", "retinanet"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                model = PyramidDetector(name).eval().requires_grad_(False)
                with patch.object(
                    sys,
                    "argv",
                    [
                        "run",
                        "calibrate",
                        "--model",
                        name,
                        "--output",
                        tmp,
                        "--samples",
                        "2",
                        "--steps",
                        "1",
                        "--patch-capacity",
                        "16",
                    ],
                ):
                    args = run.parse_args()
                rule = GaussianInliers(args.inlier_threshold)
                self.assertEqual(rule, GaussianInliers(0.9))
                with (
                    patch.object(
                        run.detector,
                        "prepare_sample",
                        lambda ds, i, norm, grad: (ds[i].requires_grad_(grad), {}),
                    ),
                    patch.object(
                        run.detector,
                        "objective",
                        objective,
                    ),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    run.calibrate(model, dataset, {}, "fp", args)
                checkpoint = torch.load(args.output / "quantized.pt", weights_only=True)
                self.assertEqual(checkpoint["format"], checkpoints.FORMAT)
                self.assertEqual(checkpoint["settings"]["inlier_selection"], rule.settings())
                self.assertNotIn("keep", checkpoint["settings"])
                self.assertEqual(checkpoint["settings"]["zero_point_policy"], FIXED_ZERO_POINT)
                self.assertEqual(checkpoint["settings"]["weight_scale_policy"], WEIGHT_SCALE_POLICY)
                reports = json.loads((args.output / "calibration_report.json").read_text())
                for row in reports:
                    if row["layer"].startswith(("neck.lateral_convs.", "neck.fpn_convs.")):
                        downsampling = max(model.get_submodule(row["layer"]).stride) > 1
                        self.assertEqual(row["precision"], "W4A16" if downsampling else "W4A4")
                        packed = checkpoint["layers"][row["layer"]]
                        self.assertEqual("activation_scale" in packed, not downsampling)
                        self.assertEqual("zero_point" in packed, not downsampling)
                    self.assertEqual(row["adamw_steps"], args.steps)
                    self.assertEqual(
                        row["weight_scale_channels"], model.get_submodule(row["layer"]).out_channels
                    )
                    self.assertEqual(
                        row["selected_sites"], row["selection_audit"]["selected_sites"]
                    )
                    self.assertGreater(row["selected_sites"], 0)
                    if row["precision"] == "W4A4":
                        self.assertEqual(row["initial_zero"], row["final_zero"])
                        self.assertEqual(
                            row["final_zero"], int(checkpoint["layers"][row["layer"]]["zero_point"])
                        )
                checkpoints.validate_checkpoint(model, checkpoint, name, "fp")


if __name__ == "__main__":
    unittest.main()
