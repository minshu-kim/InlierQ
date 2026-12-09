"""Check artifact selection and FP16-relative efficiency reports without detector hardware."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from Detector2D.benchmark import checkpoint_path, parse
from Detector2D.bench.profiles import PROFILES, markdown_table, summarize


class EfficiencyReportTests(TestCase):
    def test_latest_matching_artifact_and_explicit_override(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for prefix, kind, file in [
                ("inlierq_w4a16_g64_seed1005", "w4a16", "quantized.pt"),
                ("w4a4_boundary_off_seed1005", "w4a4", "packed.pt"),
            ]:
                saved = []
                for model, suffix, stamp in [
                    ("faster_rcnn", "a", 1),
                    ("faster_rcnn", "b", 3),
                    ("retinanet", "c", 9),
                ]:
                    artifact = root / f"{model}_{prefix}_{suffix}" / file
                    artifact.parent.mkdir()
                    artifact.touch()
                    os.utime(artifact, (stamp, stamp))
                    saved.append(artifact)
                (root / f"faster_rcnn_{prefix}_incomplete").mkdir()
                self.assertEqual(
                    checkpoint_path(root, "faster_rcnn", kind, None), saved[1].resolve()
                )
                self.assertEqual(
                    checkpoint_path(root, "faster_rcnn", kind, saved[0].parent), saved[0].resolve()
                )
                self.assertEqual(checkpoint_path(root, "retinanet", kind, None), saved[2].resolve())
                with self.assertRaises(FileNotFoundError):
                    checkpoint_path(root, "faster_rcnn", kind, root / "missing")
        self.assertEqual(parse([]).model, "faster_rcnn")

    def test_ratios_and_negative_savings_are_visible(self):
        runs = {
            p.key: [dict(images=[{"ms": t}], model_storage_bytes=size, peak_allocated_bytes=peak)]
            for p, t, size, peak in zip(PROFILES, [40, 50, 20], [200, 100, 80], [1000, 1100, 800])
        }
        table = summarize(runs)
        self.assertAlmostEqual(table[1]["model_saving_pct"], 50)
        self.assertAlmostEqual(table[1]["peak_saving_pct"], -10)
        self.assertEqual(table[2]["speedup_vs_fp16_eager"], 2)
        self.assertTrue(all("feature_graph" not in row for row in table))
        md = markdown_table(table)
        self.assertNotIn("Feature graph", md)
        self.assertTrue(all(line.count("|") == 9 for line in md.splitlines()))
        self.assertIn("-10.0%", md)
        self.assertIn("2.000x", md)
        self.assertNotIn("w4a4_cutlass", md)
        self.assertEqual(len(md.splitlines()), 5)
