"""Compare FP16, packed W4A16 and fused W4A4 on identical COCO images."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
from datetime import datetime
from pathlib import Path

from Detector2D.bench.profiles import PROFILES, markdown_table, summarize


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--w4a16", type=Path, help="InlierQ AWQ run directory or quantized.pt")
    p.add_argument("--model", choices=("faster_rcnn", "retinanet"), default="faster_rcnn")
    p.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Search for calibrated artifacts here when paths are omitted",
    )
    p.add_argument("--w4a4", type=Path, help="Boundary-off W4A4 packed.pt")
    p.add_argument(
        "--replay",
        type=Path,
        help="Previous w4a4_chain_graph.json, its directory, or a new manifest.json",
    )
    p.add_argument("--data", type=Path, help="COCO root or readable val2017 directory")
    p.add_argument(
        "--images",
        type=int,
        help="First N replay IDs, or N sampled IDs (default 100 without replay)",
    )
    p.add_argument("--rounds", type=int, default=1, help="Repeat with rotated variant order")
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path, help="Local original FP detector checkpoint")
    p.add_argument("--mmdet-root", type=Path)
    args = p.parse_args(argv)
    if args.rounds < 1 or (args.images is not None and args.images < 1):
        p.error("--rounds and --images must be positive")
    return args


def checkpoint_path(results, model, kind, supplied):
    """Prefer an explicitly named run. Otherwise select the most recently written artifact."""
    pattern, filename = {
        "w4a16": (f"{model}_inlierq_w4a16_*", "quantized.pt"),
        "w4a4": (f"{model}_w4a4_boundary_off_*", "packed.pt"),
    }[kind]
    if supplied is not None:
        path = supplied / filename if supplied.is_dir() else supplied
        if not path.is_file():
            raise FileNotFoundError(f"--{kind}: missing {path}")
        return path.resolve()
    candidates = [d / filename for d in results.glob(pattern) if (d / filename).is_file()]
    if not candidates:
        raise FileNotFoundError(
            f"No {pattern}/{filename} under {results}. Pass --{kind} explicitly."
        )
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, str(p))).resolve()


def load_reference(path, model="faster_rcnn"):
    if path is None:
        return None
    if path.is_dir():
        path = next(
            (path / n for n in ("manifest.json", "w4a4_chain_graph.json") if (path / n).is_file()),
            path,
        )
    ref = read(path)
    if ref.get("model") != model or not ref.get("images"):
        raise ValueError(f"Expected a {model} replay manifest")
    return ref


def select_rows(ids, reference, count, seed):
    if reference:
        rows = reference["images"]
        if count is not None and count > len(rows):
            raise ValueError("Too few timed images in reference")
        rows = rows[:count]
    else:
        chosen = random.Random(seed).sample(list(ids), 100 if count is None else count)
        rows = [{"image_id": i} for i in chosen]
    positions = {v: i for i, v in enumerate(ids)}
    indices = [positions[r["image_id"]] for r in rows]
    if len(set(indices)) != len(rows) or not rows:
        raise ValueError("Expected unique, nonempty image IDs")
    return rows, indices


def isolated(target, *args):
    process = mp.get_context("spawn").Process(target=target, args=args)
    process.start()
    process.join()
    if process.exitcode:
        raise SystemExit(f"{target.__name__} failed (exit {process.exitcode})")


def main(argv=None):
    args = parse(argv)
    import torch
    from Detector2D.bench.images import ValidationImages
    from Detector2D.bench.parity import verify
    from Detector2D.bench.worker import measure

    args.fold_smooth = True
    args.w4a16 = checkpoint_path(args.results_dir, args.model, "w4a16", args.w4a16)
    args.w4a4 = checkpoint_path(args.results_dir, args.model, "w4a4", args.w4a4)
    print(f"W4A16: {args.w4a16}\nW4A4:  {args.w4a4}", flush=True)
    ref = load_reference(args.replay, args.model)
    state = torch.load(args.w4a4, map_location="cpu", weights_only=True)
    args.expected_source_sha = state["source_sha256"]
    args.expected_fp_hash = state["fp_state_sha256"]
    if state["model"] != args.model:
        raise ValueError(f"Expected {args.model} packed weights, got {state['model']}")
    del state
    args.expected_fold = None
    if ref:
        if (args.expected_source_sha, args.expected_fp_hash) != (
            ref["source_sha256"],
            ref["fp_state_sha256"],
        ):
            raise ValueError("Packed W4A4 and replay fingerprints differ")
        args.expected_fold = ref.get("smooth_fold")
    args.capacity = ref["graph"]["capacity"] if ref else 2
    args.parity_policy = ref["graph"]["parity_policy"] if ref else "bounded"
    args.seed = ref["seed"] if ref else 1005
    warmup = ref["warmup"] if ref else 20
    args.data = args.data or Path(
        ref["validation_directory"] if ref else os.getenv("COCO_ROOT", "data/coco")
    )
    dataset = ValidationImages(args.data)
    rows, timed = select_rows(dataset.ids, ref, args.images, args.seed)
    plan = ([timed[i % len(timed)] for i in range(warmup)], timed)
    dataset.preload(timed)
    folder = (
        args.output
        or args.results_dir
        / (f"efficiency_{args.model}_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    ).resolve()
    if folder.is_relative_to(args.data.resolve()) or folder.is_relative_to(
        dataset.directory.resolve()
    ):
        raise ValueError("Choose an output folder outside the dataset")
    folder.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("TORCH_HOME", str(Path.cwd() / "model_cache"))
    print(f"Results: {folder}", flush=True)
    isolated(verify, args, dataset, rows[:5], timed[:5], folder / "int4_parity")
    parity = read(folder / "int4_parity" / "summary.json")
    if not parity["passed"] or parity["image_ids"] != [r["image_id"] for r in rows[:5]]:
        raise RuntimeError("INT4 output check failed")
    manifest = dict(
        model=args.model,
        source_sha256=args.expected_source_sha,
        fp_state_sha256=args.expected_fp_hash,
        smooth_fold=parity["fold_report"],
        seed=args.seed,
        warmup=warmup,
        images=rows,
        graph=dict(capacity=args.capacity, parity_policy=args.parity_policy),
        validation_directory=str(dataset.directory),
        w4a16=str(args.w4a16.resolve()),
        w4a4=str(args.w4a4.resolve()),
        rounds=args.rounds,
    )
    write(folder / "manifest.json", manifest)
    records = {p.key: [] for p in PROFILES}
    expected = None
    for i in range(args.rounds):
        dest = folder / f"round_{i + 1:02d}"
        dest.mkdir()
        k = i % len(PROFILES)
        for p in PROFILES[k:] + PROFILES[:k]:
            isolated(measure, args, p, dataset, plan, dest)
            result = read(dest / (p.key + ".json"))
            actual = [(r["image_id"], r["shape"]) for r in result["images"]]
            if [ident for ident, _ in actual] != [r["image_id"] for r in rows] or any(
                "shape" in r and r["shape"] != shape for r, (_, shape) in zip(rows, actual)
            ):
                raise ValueError("Image ID/order or shape changed from replay")
            if expected is not None and actual != expected:
                raise ValueError("Input shapes or order differ between deployments")
            expected = actual
            records[p.key].append(result)
    manifest["images"] = [dict(image_id=i, shape=s) for i, s in expected]
    write(folder / "manifest.json", manifest)
    table = summarize(records)
    write(folder / "summary.json", table)
    with (folder / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    report = markdown_table(table)
    (folder / "comparison.md").write_text(
        f"# {args.model} inference efficiency\n\n{report}\n\n"
        f"Batch size 1, {len(rows)} timed images, {warmup} warmup iterations, {args.rounds} round(s). "
        "Speedup and savings use FP16 eager as the reference. "
        "Peak memory is the maximum allocated by PyTorch during timed inference.\n",
        encoding="utf8",
    )
    print(report)
    print(f"Saved {folder / 'comparison.md'}", flush=True)


if __name__ == "__main__":
    main()
