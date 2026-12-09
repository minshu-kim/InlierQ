"""Original synchronized, single-image detector timer."""

from collections import Counter
from itertools import chain
from time import perf_counter_ns
import torch
from Detector2D import detector_common as detector


def storage_by_dtype(model):
    """Count allocated storage of registered parameters and buffers once, including views."""
    seen = set()
    sizes = Counter()
    for tensor in chain(model.parameters(), model.buffers()):
        storage = tensor.untyped_storage()
        key = (tensor.device, storage.data_ptr())
        if key not in seen:
            seen.add(key)
            sizes[str(tensor.dtype)] += storage.nbytes()
    return dict(sizes)


@torch.no_grad()
def infer_one(model, dataset, index, norm, *, measure, graphs=None):
    # Keep only this image on the GPU. Loading, preprocessing and input H2D are untimed.
    image, meta = detector.prepare_sample(dataset, index, norm)
    if graphs is not None:
        prior_setup = graphs.setup_s
        graphs.prepare(model, image, meta)
        before = graphs.replays
    torch.cuda.synchronize()
    if measure:
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter_ns()
    output = model(return_loss=False, rescale=True, img=[image], img_metas=[[meta]])
    torch.cuda.synchronize()
    if graphs is not None and graphs.replays != before + 1:
        raise RuntimeError("Expected exactly one feature-graph replay for this image")
    if not measure:
        return None
    elapsed = (perf_counter_ns() - start) / 1e6
    return {
        "graph_setup_ms": (graphs.setup_s - prior_setup) * 1000 if graphs is not None else 0.0,
        "image_id": dataset.ids[index],
        "shape": list(image.shape),
        "ms": elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "detections": sum(len(boxes) for boxes in output[0]),
    }
