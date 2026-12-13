"""python compare_cutouts.py BEFORE_CHECKOUT AFTER_CHECKOUT MODELS_DIR

Use the GPU worker's Python. Compare all installed BiRefNet checkpoints on
both repository fixtures in both precisions, without downloading weights.
The CSV has one row per load. Times exclude inference and file hashing.
"""

import csv
import gc
import hashlib
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from PIL import Image

MIB = 1024**2
GENERAL = "birefnet-general"
FIXTURES = {"portrait": "hair-woman.jpg", "drawing": "ui-raccoons.png"}


def engine(root):
    for name in list(sys.modules):
        if name.partition(".")[0] in {"engines", "birefnet"}:
            del sys.modules[name]
    sys.path.insert(0, str(root / "src/bgbg"))
    from engines.torch_birefnet import MODELS
    from engines.torch_session import Precision, TorchSession

    sys.path.pop(0)
    return TorchSession, Precision, MODELS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def measure(build, checkpoint, model, precision, images):
    cls, mode, registry = build
    spec = registry[model]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if torch.cuda.mem_get_info()[0] < 5400 * MIB:
        raise SystemExit("Less than 5400 MiB free before loading")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    session = cls(model, str(checkpoint), spec.backbone, precision=mode(precision))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    hashes = {}

    def capture(net, inputs, output):
        hashes[f"{image}_logits"] = sha(output[-1].cpu().contiguous().numpy())

    hook = session.net.register_forward_hook(capture)
    for image, picture in images.items():
        mask = session.predict(picture)[0]
        assert mask.mode == "L" and mask.size == picture.size
        hashes[f"{image}_mask"] = sha(mask.tobytes())
    hook.remove()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / MIB
    return {"load_ms": round(elapsed * 1000, 2), "peak_mib": round(peak, 2)}, hashes


def main(before, after, models):
    print(torch.__version__, torch.cuda.get_device_name())
    torch.backends.cudnn.benchmark = False
    builds = {"before": engine(before), "after": engine(after)}
    images = {
        label: Image.open(before / "tests/testdata" / name).convert("RGB")
        for label, name in FIXTURES.items()
    }
    rows = []
    pairs = 0
    for model, spec in builds["after"][2].items():
        checkpoint = models / "birefnet" / spec.fname
        if not checkpoint.is_file():
            print("Not installed:", model)
            continue
        with checkpoint.open("rb") as source:
            assert hashlib.file_digest(source, "sha256").hexdigest() == spec.sha256
        for precision in ("fp16", "fp32"):
            reference = None
            # Warm both loaders for General, then alternate which runs first.
            trials = range(5) if model == GENERAL else (1,)
            for trial in trials:
                order = list(builds) if trial % 2 else list(reversed(builds))
                for name in order:
                    stats, hashes = measure(builds[name], checkpoint, model, precision, images)
                    if reference is None:
                        reference = hashes
                    assert hashes == reference, (model, precision, name, trial, hashes, reference)
                    if trial:
                        row = dict(model=model, precision=precision, trial=trial, build=name)
                        rows.append({**row, **stats, **hashes})
            pairs += len(images)
            print(model, precision, "matched")
    if not pairs:
        raise SystemExit("No installed checkpoints")
    with open("cutouts.csv", "w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print("Matching image/model/precision combinations:", pairs)
    for precision in ("fp16", "fp32"):
        for name in builds:
            samples = [
                r for r in rows
                if r["model"] == GENERAL and r["precision"] == precision and r["build"] == name
            ]
            if samples:
                load = statistics.median(r["load_ms"] for r in samples)
                peak = max(r["peak_mib"] for r in samples)
                print(f"General {precision} {name}: {load:.1f} ms, {peak:.1f} MiB")


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
