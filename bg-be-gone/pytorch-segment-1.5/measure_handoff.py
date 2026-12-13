"""python measure_handoff.py CHECKOUT MODELS_DIR

Run once for each checkout, with the GPU worker's Python. Use real SAM 2.1
Large, simulate a failed PyTorch load and 6,000 MiB free, and stop at the
ONNX Runtime session boundary. No ONNX weights are loaded or downloaded.
"""

import hashlib
import os
import sys
from pathlib import Path

root, models = (Path(arg).resolve() for arg in sys.argv[1:])
sys.path.insert(0, str(root / "src/bgbg"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import worker
import numpy as np
import torch
from PIL import Image

import sam2_image
import segmentation
from engines import Precision, torch_sam


class AtOnnxLoad(Exception):
    """Stop before ONNX Runtime allocates anything."""


def stop_at_load(model, providers):
    assert model == "birefnet-general"
    raise AtOnnxLoad


def fail_load(model, precision, progress):
    raise worker.torch_birefnet.TorchEngineError("simulated load failure")


def allocated():
    torch.cuda.synchronize()
    return torch.cuda.memory_allocated() / 2**20


def box_mask():
    decoded = session.decode(box=(278, 40, 1278, 1067))
    return session.full_mask(decoded), decoded.low


def compare(stage):
    for i in range(3):
        mask, low = box_mask()
        digest = hashlib.sha256(mask.tobytes()).hexdigest()
        pixels = np.count_nonzero(mask != expected)
        delta = np.abs(low - original).max()
        print(stage, i, "changed pixels:", pixels, "max logit change:", delta, digest, file=sys.stderr)


if torch.cuda.mem_get_info()[0] < 5400 * 2**20:
    raise SystemExit("Less than 5400 MiB free before loading")
worker._engine = worker.selection.Engine.TORCH
worker._torch.start()
worker._torch.wait()
assert worker._torch.runs(worker.TorchModel.BIREFNET), worker._torch.status()
assert worker._gpu_hint(), "ONNX Runtime needs a GPU provider"
image = Image.open(root / "tests/testdata/hair-woman.jpg").convert("RGB")
model = sam2_image.load("large", str(models / "sam/sam2.1_hiera_large.pt"))
session = segmentation.SamSession("large", "sam2", torch_sam.TorchSam2(model))
session.encode(image)
expected, original = box_mask()
print("First mask:", hashlib.sha256(expected.tobytes()).hexdigest(), file=sys.stderr)
compare("resident")
worker._seg = {"session": session}
worker._torch.new_session = fail_load
worker.ort_engine.new_session = stop_at_load
worker.plat.probe_vram = lambda: {"total": 12288, "free": 6000, "gpu": True}
before = allocated()
try:
    worker.get_session(("birefnet-general", Precision.HALF), 1)
except AtOnnxLoad:
    handoff = allocated()
else:
    raise AssertionError("did not reach ONNX Runtime")
print(f"SAM encoder resident: {session.encoder_loaded}", file=sys.stderr)
print(f"PyTorch live MiB: {before:.1f} before, {handoff:.1f} at handoff", file=sys.stderr)
compare("handoff")
if session.encoder_loaded:
    session.release_encoder()
    compare("manual release")
session.encode(image)
compare("reloaded")
