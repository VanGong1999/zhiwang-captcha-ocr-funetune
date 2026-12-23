"""Shared data / model / inference helpers for clickword glyph classification."""
import json
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
ANNOTATIONS = DATASET / "annotations" / "clickword.jsonl"
SPLITS = ROOT / "splits.json"
VOCAB_FILE = ROOT / "vocab.json"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_rows():
    return [json.loads(line) for line in ANNOTATIONS.read_text().splitlines() if line.strip()]


def build_vocab(rows):
    chars = sorted({b["char"] for r in rows for b in r["boxes"]})
    vocab = {"chars": chars, "stoi": {c: i for i, c in enumerate(chars)}}
    VOCAB_FILE.write_text(json.dumps(vocab, ensure_ascii=False, indent=1))
    return vocab


def load_vocab():
    v = json.loads(VOCAB_FILE.read_text())
    return v["chars"], v["stoi"]


def image_path(sample_id):
    return DATASET / "data" / sample_id / "image.png"


def crop_box(im, box, margin=0.15, out_size=64):
    """Square crop centered on box with relative margin, edge-padded, resized."""
    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
    w, h = x2 - x1, y2 - y1
    side = max(w, h) * (1.0 + 2.0 * margin)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    arr = np.asarray(im)
    H, W = arr.shape[:2]
    left, top = cx - side / 2.0, cy - side / 2.0
    # integer window, with edge padding if outside
    iw = int(round(side))
    l = int(round(left))
    t = int(round(top))
    pad_l = max(0, -l)
    pad_t = max(0, -t)
    pad_r = max(0, l + iw - W)
    pad_b = max(0, t + iw - H)
    if pad_l or pad_t or pad_r or pad_b:
        arr = np.pad(arr, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="edge")
        l += pad_l
        t += pad_t
    patch = arr[t:t + iw, l:l + iw]
    im2 = Image.fromarray(patch).resize((out_size, out_size), Image.BILINEAR)
    return np.asarray(im2, dtype=np.uint8)


def load_crops(rows, out_size=64, margin=0.15):
    """Returns crops (N,H,W,3 uint8), labels (N,), sample_idx (N,), chars list."""
    crops, labels, sample_idx, chars = [], [], [], []
    cache = {}
    for si, r in enumerate(rows):
        sid = r["id"]
        if sid not in cache:
            cache[sid] = Image.open(image_path(sid)).convert("RGB")
        im = cache[sid]
        for b in r["boxes"]:
            crops.append(crop_box(im, b, margin=margin, out_size=out_size))
            chars.append(b["char"])
            sample_idx.append(si)
    return np.stack(crops), np.array(labels if labels else [], dtype=np.int64), np.array(sample_idx), chars


class CropDataset(torch.utils.data.Dataset):
    def __init__(self, crops, labels, train, size=64):
        self.crops = crops
        self.labels = labels
        self.train = train
        self.size = size
        self.aug = T.Compose([
            T.RandomApply([T.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.85, 1.15),
                                          shear=(-5, 5, -5, 5), fill=128)], p=0.8),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
            T.RandomApply([T.RandomAutocontrast(p=1.0)], p=0.15),
        ])

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        x = torch.from_numpy(self.crops[i]).permute(2, 0, 1)  # uint8 CHW
        if self.train:
            x = self.aug(x)
        x = x.float() / 255.0
        x = T.functional.normalize(x, MEAN, STD)
        return x, int(self.labels[i])


def build_model(arch, num_classes, pretrained=True, drop=0.2):
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, drop_rate=drop)


@torch.no_grad()
def predict_probs(model, crops, size=64, dev=None, batch_size=256):
    """crops: (N,H,W,3) uint8. Returns (N,C) softmax probs on CPU."""
    dev = dev or device()
    ds = CropDataset(crops, np.zeros(len(crops), dtype=np.int64), train=False, size=size)
    out = []
    for i in range(0, len(ds), batch_size):
        x = torch.stack([ds[j][0] for j in range(i, min(i + batch_size, len(ds)))]).to(dev)
        out.append(model(x).softmax(-1).float().cpu())
    return torch.cat(out)


def load_checkpoint(path, dev=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = build_model(cfg["arch"], cfg["num_classes"], pretrained=False, drop=cfg.get("drop", 0.2))
    model.load_state_dict(ckpt["state_dict"])
    dev = dev or device()
    return model.to(dev).eval(), cfg
