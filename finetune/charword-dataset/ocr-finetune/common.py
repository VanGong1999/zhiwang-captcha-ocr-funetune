import io
import json
import random
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as TF
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
ANNOTATIONS = DATASET / "annotations" / "charword.jsonl"
RELABELS = ROOT / "relabels.json"
SPLITS = ROOT / "splits.json"
N_POS, N_CLS = 4, 10
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# Light test-time augmentation: the captcha generator jitters position/scale/angle,
# so averaging over a few small geometric perturbations makes predictions more robust.
TTA_OPS = [
    {},
    {"scale": 0.93},
    {"scale": 1.07},
    {"dx": -2.0},
    {"dx": 2.0},
    {"dy": -1.0},
    {"dy": 1.0},
    {"angle": 1.5},
    {"angle": -1.5},
]


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_rows():
    rows = [json.loads(line) for line in ANNOTATIONS.read_text().splitlines() if line.strip()]
    if RELABELS.exists():
        relabel = json.loads(RELABELS.read_text())
        for r in rows:
            if r["id"] in relabel:
                r["text"] = relabel[r["id"]]
    return rows


def image_path(sample_id):
    return DATASET / "data" / sample_id / "image.jpg"


def load_image(path):
    return np.asarray(Image.open(path).convert("RGB"))


def encode(text):
    return torch.tensor([int(c) for c in text], dtype=torch.long)


def decode(indices):
    return "".join(str(int(i)) for i in indices)


def draw_random_lines(img):
    """Mimic the captcha's black interference strokes."""
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(random.randint(1, 2)):
        x0, y0 = random.uniform(0, w * 0.3), random.uniform(0, h)
        x1, y1 = random.uniform(w * 0.6, w), random.uniform(0, h)
        draw.line([(x0, y0), (x1, y1)], fill=(0, 0, 0), width=random.randint(1, 3))
    return img


class CharwordDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, size, train):
        self.images = images
        self.labels = labels
        self.size = size
        self.train = train
        self.aug = T.Compose([
            T.RandomApply([T.RandomAffine(degrees=4, translate=(0.04, 0.08), scale=(0.92, 1.08), shear=(-8, 8, -3, 3), fill=235)], p=0.8),
            T.RandomApply([T.ColorJitter(0.3, 0.3, 0.3, 0.05)], p=0.6),
            T.RandomGrayscale(p=0.1),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 0.8))], p=0.2),
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = Image.fromarray(self.images[i])
        if self.train:
            if random.random() < 0.4:
                img = draw_random_lines(img)
            if random.random() < 0.3:
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=random.randint(40, 90))
                img = Image.open(buf).convert("RGB")
        x = TF.to_image(img)
        x = TF.resize(x, list(self.size), antialias=True)
        if self.train:
            x = self.aug(x)
        x = TF.to_dtype(x, torch.float32, scale=True)
        x = TF.normalize(x, MEAN, STD)
        return x, self.labels[i]


class DigitNet(nn.Module):
    def __init__(self, arch, pretrained=True, drop=0.2, pool_w=8):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=pretrained, num_classes=0, global_pool="")
        c = self.backbone.num_features
        self.pool = nn.AdaptiveAvgPool2d((1, pool_w))
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(c * pool_w, N_POS * N_CLS)

    def forward(self, x):
        f = self.backbone.forward_features(x)
        f = self.pool(f).flatten(1)
        return self.head(self.drop(f)).view(-1, N_POS, N_CLS)


def build_model(cfg, pretrained=False):
    return DigitNet(cfg["arch"], pretrained=pretrained, drop=cfg.get("drop", 0.2))


def load_checkpoint(path, dev):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(dev).eval(), ckpt["cfg"]


@torch.no_grad()
def predict_probs(model, images, size, dev, batch_size=256):
    ds = CharwordDataset(images, torch.zeros(len(images), N_POS, dtype=torch.long), size, train=False)
    out = []
    for i in range(0, len(ds), batch_size):
        x = torch.stack([ds[j][0] for j in range(i, min(i + batch_size, len(ds)))]).to(dev)
        out.append(model(x).softmax(-1).float().cpu())
    return torch.cat(out)


def apply_tta(images, op):
    if not op:
        return images
    out = []
    for im in images:
        pil = TF.affine(Image.fromarray(im), angle=op.get("angle", 0.0),
                        translate=[op.get("dx", 0.0), op.get("dy", 0.0)],
                        scale=op.get("scale", 1.0), shear=[0.0, 0.0], fill=(236, 236, 236))
        out.append(np.asarray(pil))
    return out


@torch.no_grad()
def predict_probs_tta(model, images, size, dev, batch_size=256, ops=TTA_OPS):
    total = 0
    for op in ops:
        total = total + predict_probs(model, apply_tta(images, op), size, dev, batch_size)
    return total / len(ops)
