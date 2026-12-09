"""Regression tests for the fixed deployment policies and benchmark reports."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch

from Detector2D import benchmark
from Detector2D.bench.parity import heads
from tests.detectors import SyntheticDetector
from Detector2D.bench.profiles import PROFILES, summarize
from Detector2D.bench import worker


class BenchmarkPolicyTest(unittest.TestCase):
    def test_retina_predictions_captured_when_parent_forward_is_called_directly(self):
        net = SyntheticDetector(regnet=True).eval()
        cache = {}
        with torch.no_grad(), contextlib.ExitStack() as hooks:
            stages = heads(net, cache, hooks)
            feature = net.neck(torch.zeros(1, 8, 8, 8))
            levels = [feature, feature[:, :, ::2, ::2]]
            for level in levels:
                cls, reg = net.bbox_head.forward((level,))
                self.assertTrue(torch.equal(cache["retina_cls"][-1], cls[0]))
                self.assertTrue(torch.equal(cache["retina_reg"][-1], reg[0]))
        self.assertEqual(set(stages), {"fpn", "retina_cls", "retina_reg"})
        self.assertEqual(
            {name: len(cache[name]) for name in stages},
            {"fpn": 1, "retina_cls": 2, "retina_reg": 2},
        )

    def test_fixed_profiles_and_no_switch(self):
        self.assertEqual(
            [(p.key, p.capture_features) for p in PROFILES],
            [("fp16", False), ("w4a16", False), ("w4a4", True)],
        )
        for flag in ("--graph", "--no-graph"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                benchmark.parse(["--w4a16", "a", "--w4a4", "b", flag])

    def test_replay_and_fixed_input_ids(self):
        rows = [{"image_id": 2, "shape": [1, 3, 32, 48]}, {"image_id": 1, "shape": [1, 3, 48, 32]}]
        self.assertEqual(
            benchmark.select_rows([1, 2, 3], {"images": rows}, None, 0), (rows, [1, 0])
        )

    def test_report_denominator_is_fp16_eager(self):
        runs = {
            p.key: [
                {
                    "images": [{"ms": x} for x in (scale, scale * 3)],
                    "peak_allocated_bytes": 2**20,
                    "model_storage_bytes": 2**19,
                }
            ]
            for p, scale in zip(PROFILES, (12, 20, 8))
        }
        out = summarize(runs)
        self.assertEqual([r["speedup_vs_fp16_eager"] for r in out], [1.0, 0.6, 1.5])
        self.assertEqual(out[1]["model_mib"], 0.5)

    def test_workers_create_graph_only_for_w4a4(self):
        args = SimpleNamespace(seed=1005, capacity=2, parity_policy="bounded")
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            folder = Path(tmp)
            stack.enter_context(
                patch.object(worker, "load_deployment", return_value=(object(), {}, {}))
            )
            stack.enter_context(
                patch.object(worker, "storage_by_dtype", return_value={"fp16": 100})
            )
            stack.enter_context(patch.object(worker.torch, "cuda", MagicMock()))
            worker.torch.cuda.get_device_name.return_value = "test"
            graph = stack.enter_context(patch.object(worker, "FeatureGraphs"))
            graph.return_value.report.return_value = {"scope": "features"}
            timer = stack.enter_context(
                patch.object(
                    worker, "infer_one", return_value={"ms": 1.0, "peak_allocated_bytes": 1024}
                )
            )
            for i, p in enumerate(PROFILES):
                timer.reset_mock()
                worker.measure(args, p, None, ([1], [1]), folder)
                self.assertEqual(
                    [call.kwargs["measure"] for call in timer.call_args_list], [False, True]
                )
                for call in timer.call_args_list:
                    self.assertEqual(
                        call.kwargs["graphs"] is graph.return_value, p.capture_features
                    )
                doc = json.loads((folder / (p.key + ".json")).read_text())
                self.assertEqual(doc["graph"] is not None, p.capture_features)
            self.assertEqual(graph.call_count, 1)


if __name__ == "__main__":
    unittest.main()
