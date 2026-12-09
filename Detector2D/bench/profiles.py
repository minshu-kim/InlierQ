"""The benchmark has one fixed inference policy per deployment profile."""

from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class Profile:
    key: str
    precision: str
    backend: str

    @property
    def capture_features(self):
        return self.precision == "W4A4"


PROFILES = (
    Profile("fp16", "FP16", "MMCV"),
    Profile("w4a16", "W4A16", "packed weights + FP16 Conv"),
    Profile("w4a4", "W4A4", "fused INT4 MMA"),
)


def summarize(reports):
    import numpy as np

    result = []
    for profile in PROFILES:
        runs = reports[profile.key]
        times = [image["ms"] for run in runs for image in run["images"]]
        result.append(
            dict(
                variant=profile.key,
                precision=profile.precision,
                backend=profile.backend,
                mean_ms=mean(times),
                p95_ms=float(np.percentile(times, 95)),
                peak_mib=max(run["peak_allocated_bytes"] for run in runs) / 2**20,
                model_mib=max(run["model_storage_bytes"] for run in runs) / 2**20,
            )
        )
    for row in result:
        row["speedup_vs_fp16_eager"] = result[0]["mean_ms"] / row["mean_ms"]
        row["model_saving_pct"] = 100 * (1 - row["model_mib"] / result[0]["model_mib"])
        row["peak_saving_pct"] = 100 * (1 - row["peak_mib"] / result[0]["peak_mib"])
    return result


def markdown_table(rows):
    """Use the same table for the terminal and the shareable report."""
    lines = [
        "| Deployment | Model MiB | Model saving | Peak MiB | Peak saving | Mean ms | P95 ms | Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['model_mib']:.2f} | {r['model_saving_pct']:.1f}% "
            f"| {r['peak_mib']:.2f} | {r['peak_saving_pct']:.1f}% | {r['mean_ms']:.2f} "
            f"| {r['p95_ms']:.2f} | {r['speedup_vs_fp16_eager']:.3f}x |"
        )
    return "\n".join(lines)
