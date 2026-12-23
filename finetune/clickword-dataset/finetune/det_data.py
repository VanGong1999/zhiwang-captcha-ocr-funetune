"""Datasets for the class-agnostic glyph detector (real corrected boxes + synthetic images)."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from data_cls import ROOT, SPLITS, image_path, load_corrected
from det_model import IN_H, IN_W

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_real_records():
    recs = {r["id"]: r for r in load_corrected()}
    splits = json.loads(SPLITS.read_text())
    out = {}
    for split in ["train", "val", "test"]:
        items = []
        for sid in splits[split]:
            r = recs[sid]
            boxes = np.array([g["box"] for g in r["glyphs"]], dtype=np.float32)
            items.append({"path": str(image_path(sid)), "boxes": boxes, "id": sid})
        out[split] = items
    return out


def load_synth_images(synth_dir, limit=0):
    d = Path(synth_dir)
    imgs = np.load(d / "img.npy", mmap_mode="r")
    boxes = np.load(d / "box.npy")
    chars = np.load(d / "char.npy")
    hidden = np.load(d / "hid.npy")
    n = len(boxes)
    if limit and limit < n:
        sel = np.arange(limit)
        imgs = imgs[:limit]; boxes = boxes[:limit]; chars = chars[:limit]; hidden = hidden[:limit]
    return {"imgs": imgs, "boxes": boxes, "chars": chars, "hidden": hidden, "n": len(boxes)}


def augment_image(img, boxes, rng):
    """img: uint8 (155,310,3) ndarray; boxes: (K,4). Light photometric augmentation."""
    img = img.astype(np.float32)
    if rng.random() < 0.7:
        gain = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)
        bias = rng.uniform(-12, 12)
        img = img * gain + bias
    if rng.random() < 0.2:
        img = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0))), dtype=np.float32)
    if rng.random() < 0.35:
        img = img + rng.normal(0, rng.uniform(1, 6), size=img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


class DetDataset(torch.utils.data.Dataset):
    def __init__(self, items, synth=None, train=True, seed=0, synth_repeat=1):
        self.items = items
        self.synth = synth
        self.train = train
        self.seed = seed
        self.n_real = len(items)
        self.n_synth = (synth["n"] * synth_repeat) if synth is not None else 0
        self.synth_repeat = synth_repeat
        self.rng = random.Random(seed)

    def __len__(self):
        return self.n_real + self.n_synth

    def _prep(self, img):
        im = Image.fromarray(img).resize((IN_W, IN_H), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, i):
        rng = self.rng if not self.train else random.Random((self.seed * 1000003 + i * 7919 + random.randrange(1 << 30)) & 0x7FFFFFFF)
        if i < self.n_real:
            it = self.items[i]
            img = np.asarray(Image.open(it["path"]).convert("RGB"))
            boxes = it["boxes"]
        else:
            s = self.synth
            j = (i - self.n_real) % s["n"]
            img = np.asarray(s["imgs"][j])
            boxes = s["boxes"][j]
        if self.train:
            img = augment_image(img, boxes, rng)
        return self._prep(img), torch.from_numpy(np.asarray(boxes, dtype=np.float32))


def collate(batch):
    imgs = torch.stack([b[0] for b in batch])
    boxes = [b[1] for b in batch]
    return imgs, boxes


def iou_matrix(a, b):
    """a: (N,4), b: (M,4) numpy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(1e-6, area_a[:, None] + area_b[None, :] - inter)
