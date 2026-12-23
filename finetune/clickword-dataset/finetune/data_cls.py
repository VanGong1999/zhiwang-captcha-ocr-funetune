"""Data helpers for combined real + synthetic clickword glyph classification."""
import json
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2 as T
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
CORRECTED = ROOT / "annotations_corrected.jsonl"
SPLITS = ROOT / "splits.json"
VOCAB_FILE = ROOT / "vocab.json"
SYNTH_DIR = ROOT / "synth_crops"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def load_vocab():
    v = json.loads(VOCAB_FILE.read_text())
    return v["chars"], v["stoi"]


def load_corrected():
    return [json.loads(l) for l in CORRECTED.read_text().splitlines() if l.strip()]


def image_path(sample_id):
    return DATASET / "data" / sample_id / "image.png"


def crop_box(im, box, margin=0.15, out_size=64):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    side = max(w, h) * (1.0 + 2.0 * margin)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    arr = np.asarray(im)
    H, W = arr.shape[:2]
    iw = max(1, int(round(side)))
    l = int(round(cx - side / 2.0))
    t = int(round(cy - side / 2.0))
    pad_l = max(0, -l); pad_t = max(0, -t)
    pad_r = max(0, l + iw - W); pad_b = max(0, t + iw - H)
    if pad_l or pad_t or pad_r or pad_b:
        arr = np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
        l += pad_l; t += pad_t
    patch = arr[t:t + iw, l:l + iw]
    return np.asarray(Image.fromarray(patch).resize((out_size, out_size), Image.BILINEAR), dtype=np.uint8)


def load_real_crops(records, stoi, out_size=64, margin=0.15, include_decoy_min_score=None):
    """records: list of corrected annotation dicts. Returns crops uint8, labels int64, ids list."""
    crops, labels, ids = [], [], []
    cache = {}
    for r in records:
        sid = r["id"]
        if sid not in cache:
            cache[sid] = Image.open(image_path(sid)).convert("RGB")
        im = cache[sid]
        for g in r["glyphs"]:
            if g["is_target"]:
                ch = g["char"]
            else:
                if include_decoy_min_score is None or g["score"] < include_decoy_min_score or g.get("char") is None:
                    continue
                ch = g["char"]
            b = g["box"]
            crops.append(crop_box(im, (b[0], b[1], b[2], b[3]), margin=margin, out_size=out_size))
            labels.append(stoi[ch])
            ids.append(sid)
    return np.stack(crops), np.array(labels, dtype=np.int64), ids


_MEMMAPS = {}


def _mm(path):
    if path not in _MEMMAPS:
        _MEMMAPS[path] = np.load(path, mmap_mode="r")
    return _MEMMAPS[path]


def worker_init(_):
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


class CombinedCropDataset(torch.utils.data.Dataset):
    """Concat of real crops + synthetic crops with identical training augmentation.

    Crops may be numpy arrays or npy file paths (loaded lazily as memmap in workers to
    avoid duplicating large arrays across DataLoader worker processes).
    """

    def __init__(self, real_crops, real_labels, synth_crops=None, synth_labels=None, train=True,
                 synth_repeat=1, real_weight=1):
        self.real_crops = real_crops if isinstance(real_crops, (str, Path)) else None
        self.real_crops_arr = real_crops if isinstance(real_crops, np.ndarray) else None
        self.real_labels = real_labels
        self.synth_path = synth_crops if isinstance(synth_crops, (str, Path)) else None
        self.synth_crops = synth_crops if not isinstance(synth_crops, (str, Path)) else None
        self.synth_labels = synth_labels
        self.train = train
        self.n_real = len(real_labels) * real_weight
        self.n_synth = (len(synth_labels) * synth_repeat) if synth_labels is not None else 0
        self.real_weight = real_weight
        self.synth_repeat = synth_repeat
        self.aug = T.Compose([
            T.RandomApply([T.RandomAffine(degrees=14, translate=(0.10, 0.10), scale=(0.82, 1.18),
                                          shear=(-6, 6, -6, 6), fill=128)], p=0.85),
            T.RandomApply([T.ColorJitter(0.45, 0.45, 0.45, 0.12)], p=0.8),
            T.RandomGrayscale(p=0.12),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.2))], p=0.25),
            T.RandomApply([T.RandomAutocontrast(p=1.0)], p=0.15),
        ])

    def __len__(self):
        return self.n_real + self.n_synth

    def _finish(self, u8):
        x = u8.permute(2, 0, 1)  # uint8 CHW
        if self.train:
            x = self.aug(x)
            # light random noise
            if torch.rand(1).item() < 0.3:
                x = x + torch.randn_like(x.float()) * float(torch.rand(1).item() * 6.0)
            x = x.float().clamp(0, 255) / 255.0
        else:
            x = x.float() / 255.0
        return T.functional.normalize(x, MEAN, STD)

    def __getitem__(self, i):
        if i < self.n_real:
            j = i % len(self.real_labels)
            src = _mm(self.real_crops) if self.real_crops is not None else self.real_crops_arr
            return self._finish(torch.from_numpy(np.asarray(src[j]))), int(self.real_labels[j])
        i -= self.n_real
        j = i % len(self.synth_labels)
        src = _mm(self.synth_path) if self.synth_path is not None else self.synth_crops
        return self._finish(torch.from_numpy(np.asarray(src[j]))), int(self.synth_labels[j])


@torch.no_grad()
def predict_probs(model, crops, dev, batch_size=512):
    model.eval()
    out = []
    for i in range(0, len(crops), batch_size):
        x = torch.from_numpy(crops[i:i + batch_size]).permute(0, 3, 1, 2).float() / 255.0
        x = T.functional.normalize(x, MEAN, STD).to(dev)
        out.append(model(x).softmax(-1).float().cpu())
    return torch.cat(out)


def tta_probs(model, crops, dev, ops=None):
    """Light geometric TTA on 64x64 crops (pad-based shifts / scale / small angle)."""
    if ops is None:
        ops = [{}, {"dx": 3}, {"dx": -3}, {"dy": 3}, {"dy": -3},
               {"scale": 0.92}, {"scale": 1.08}, {"angle": 2.5}, {"angle": -2.5}]
    out = None
    for op in ops:
        if not op:
            c = crops
        else:
            x = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255.0
            x = T.functional.affine(
                x, angle=op.get("angle", 0.0),
                translate=[int(op.get("dx", 0)), int(op.get("dy", 0))],
                scale=op.get("scale", 1.0), shear=[0.0, 0.0], fill=[128.0, 128.0, 128.0])
            c = (x.permute(0, 2, 3, 1).clamp(0, 255).numpy()).astype(np.uint8)
        p = predict_probs(model, c, dev)
        out = p if out is None else out + p
    return out / len(ops)
