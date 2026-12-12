"""Run with bg-be-gone's GPU worker Python and locally installed weights.

python compare.py BEFORE_CHECKOUT AFTER_CHECKOUT MODELS_DIR
Writes trials.csv, parity.csv and the two comparison PNGs in the current directory.
The photo and its derivatives are CC BY-SA 4.0, Basile Morin:
https://commons.wikimedia.org/wiki/File:Smiling_young_woman_while_dancing.jpg
"""

import csv
import gc
import hashlib
import importlib
import json
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps, __version__ as pillow_version

before, after, models = (Path(p).resolve() for p in sys.argv[1:])
fixtures = before / 'tests/testdata'
inputs = {
    'portrait': Image.open(fixtures / 'hair-woman.jpg').convert('RGB'),
    'drawing': Image.open(fixtures / 'ui-raccoons.png').convert('RGB'),
}
boxes = {'portrait': (278, 40, 1278, 1067), 'drawing': (130, 486, 556, 929)}
trials = []
parity = []
references = {}
outputs = {}
kept = {}


def load(root):
    # Retain references to each checkout's modules, not copies of the functions.
    sys.path.insert(0, str(root / 'src/bgbg'))
    for name in list(sys.modules):
        if name.split('.')[0] in ('segmentation', 'engines', 'sam2_image', 'vitmatte'):
            del sys.modules[name]
    modules = [importlib.import_module(name) for name in (
        'segmentation', 'engines.torch_sam', 'sam2_image', 'engines.torch_vitmatte', 'vitmatte'
    )]
    for module in modules:
        assert Path(module.__file__).resolve().is_relative_to(root)
    sys.path.pop(0)
    return modules


def digest(value):
    return hashlib.sha256(value).hexdigest()


def compare(key, side, value):
    pair = references.setdefault(key, {})
    pair[side] = value
    if len(pair) == 2:
        assert pair['before'] == pair['after'], key
        parity.append((key, pair['before'], pair['after']))


def free():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def features(session):
    return [digest(t.cpu().contiguous().numpy()) for t in session.backend._features]


def sam(side, modules):
    seg, engine, sam2, _, _ = modules
    free()
    idle = torch.cuda.memory_allocated()
    model = sam2.load('large', str(models / 'sam/sam2.1_hiera_large.pt'))
    session = seg.SamSession('large', 'sam2', engine.TorchSam2(model))
    for name, image in inputs.items():
        session.encode(image)
        torch.cuda.synchronize()
        mib = (torch.cuda.memory_allocated() - idle) / 2**20
        print(side, name, 'SAM 2.1 Large live MiB', round(mib, 2), flush=True)
        trials.append(('SAM live', name, side, 1, '', mib))
        first = features(session)
        for i, value in enumerate(first):
            compare(f'{name} feature {i}', side, value)
        session.release_encoder()
        assert not session.encoder_loaded
        mask = session.full_mask(session.decode(box=boxes[name]))
        compare(f'{name} box after release', side, digest(mask))
        outputs[side, name] = Image.fromarray(mask).convert('L')
        session.encode(image)
        assert session.encoder_loaded and features(session) == first, name
        if side == 'before':
            # Capture surviving low-resolution predictions before any cleanup.
            crops = []
            finish = session._finished

            def record(crop, clean, smooth):
                crops.append(crop.copy())
                return finish(crop, clean, smooth)

            session._finished = record
            count, masks = session.scan_masks(points_per_side=32)
            for mask in masks:
                pass
            del session._finished
            assert len(crops) == count and count > 0
            kept[name] = crops
            print(name, 'survivors', count, flush=True)


def normalized(record):
    if isinstance(record, dict):
        return {key: normalized(value) for key, value in record.items()}
    if isinstance(record, list):
        return [normalized(value) for value in record]
    if isinstance(record, str) and Path(record).is_absolute():
        return digest(Path(record).read_bytes())
    return record


def objects(name, side, seg, run):
    image = inputs[name]
    session = seg.SamSession('large', 'sam2', None)
    session._size = image.size
    crops = kept[name]
    masks = (session._upscale(session._finished(c, seg.Cleanup.ON, seg.Smoothing.ON))
             for c in crops)
    with tempfile.TemporaryDirectory() as folder:
        start = perf_counter()
        maps, records, layers = seg.save_objects(masks, image.size, folder, 'scan', total=len(crops))
        ms = 1000 * (perf_counter() - start)
        assert len(records) == len(crops)
        hard = [(i, layer.bbox, digest(layer.crop)) for i, layer in layers]
        raw = json.dumps(normalized([maps, records, hard]), sort_keys=True).encode()
        if run:
            trials.append(('Find all output', name, side, run, ms, ''))
            compare(f'{name} {len(records)} objects run {run}', side, digest(raw))


def matte(quality, precision, stacks):
    nets = {}
    weights = {}
    for side, (_, _, _, engine, vit) in stacks.items():
        # Matter imports vitmatte lazily inside its constructor.
        sys.modules['vitmatte'] = vit
        level = engine.EdgeQuality(quality)
        path = models / 'vitmatte' / engine.VITMATTE[level].name
        free()
        idle = torch.cuda.memory_allocated()
        nets[side] = engine.Matter(level, str(path), engine.Device.GPU, engine.Precision(precision))
        weights[side] = torch.cuda.memory_allocated() - idle
    for name, size in [('portrait', (1024, 1024)), ('drawing', (685, 389))]:
        image = inputs[name]
        mask = outputs['before', name]
        if name == 'drawing':
            image = image.crop((0, 435, 600, 970))
            mask = mask.crop((0, 435, 600, 970))
        tile = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
        hard = np.asarray(ImageOps.fit(mask, size, method=Image.Resampling.NEAREST)) > 0
        tri = np.rint(stacks['before'][0].trimap_of(hard, band=24) * 255).astype(np.uint8)
        rgb = np.asarray(tile)
        reference = None
        stage = f'{quality} {precision}'
        for run in range(7):
            order = list(nets) if run % 2 == 0 else list(reversed(nets))
            for side in order:
                torch.cuda.synchronize()
                idle = torch.cuda.memory_allocated() - weights[side]
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                alpha = nets[side].infer(rgb, tri)
                torch.cuda.synchronize()
                ms = 1000 * (perf_counter() - start)
                peak = (torch.cuda.max_memory_allocated() - idle) / 2**20
                if reference is None:
                    reference = alpha
                delta = int(np.count_nonzero(alpha != reference))
                assert delta == 0, (stage, name, run, side, delta)
                if run:
                    trials.append((stage, name, side, run, ms, peak))
                if run == 6 and quality == 'finest' and precision == 'fp32':
                    outputs[side, name, 'matte'] = Image.fromarray(np.rint(alpha * 255).astype('uint8'))
                    outputs[name, 'tile'] = tile
                if run == 6:
                    compare(f'{name} {stage} raw alpha', side, digest(np.ascontiguousarray(alpha)))
        print(stage, name, size, 'different opacity values:', delta, flush=True)
    for net in nets.values():
        net.release()


def figure(name):
    tile = outputs[name, 'tile']
    w, h = tile.size
    zoom = (42, 451, 298, 707) if name == 'portrait' else (147, 0, 403, 256)
    paper = '#f5f7fa'
    width = 428
    height = round(h * width / w)
    sheet = Image.new('RGB', (3 * width + 32, height + 355), paper)
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=18)
    for i, label in enumerate(('Input', 'v1.5.0', 'This change')):
        x = 8 + i * (width + 8)
        if i == 0:
            view = tile
            detail = tile
        else:
            alpha = outputs[('before', 'after')[i - 1], name, 'matte']
            view = Image.composite(tile, Image.new('RGB', tile.size, '#233044'), alpha)
            detail = alpha.convert('RGB')
        pen.text((x + 6, 11), label, font=font, fill='#14233c')
        sheet.paste(view.resize((width, height), Image.Resampling.LANCZOS), (x, 46))
        caption = 'Detail, original pixels' if i == 0 else 'Detail, opacity'
        pen.text((x + 6, height + 57), caption, font=small, fill='#14233c')
        sheet.paste(detail.crop(zoom), (x + (width - 256) // 2, height + 88))
    sheet.save(f'{name}.png')


print('PyTorch', torch.__version__, torch.cuda.get_device_name(), 'NumPy', np.__version__,
      'SciPy', scipy.__version__, 'Pillow', pillow_version, flush=True)
stacks = {'before': load(before), 'after': load(after)}
for side, modules in stacks.items():
    sam(side, modules)
free()
for name in inputs:
    for run in range(7):
        for side in (list(stacks) if run % 2 else list(reversed(stacks))):
            objects(name, side, stacks[side][0], run)
for quality in ('refined', 'finest'):
    for precision in ('fp16', 'fp32'):
        matte(quality, precision, stacks)
        free()
for name in inputs:
    figure(name)
with open('trials.csv', 'w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    writer.writerow(('stage', 'input', 'version', 'run', 'milliseconds', 'allocated_MiB'))
    writer.writerows(trials)
with open('parity.csv', 'w', newline='', encoding='utf-8') as file:
    writer = csv.writer(file)
    writer.writerow(('output', 'before_sha256', 'after_sha256'))
    writer.writerows(parity)
for key in dict.fromkeys(row[:3] for row in trials):
    rows = [row for row in trials if row[:3] == key]
    times = [row[4] for row in rows if row[4] != '']
    memory = [row[5] for row in rows if row[5] != '']
    print(*key, 'median ms', round(statistics.median(times), 2) if times else '-',
          'max MiB', round(max(memory), 2) if memory else '-')
assert len(references) == len(parity)
print('Matching SHA-256 pairs:', len(parity))
