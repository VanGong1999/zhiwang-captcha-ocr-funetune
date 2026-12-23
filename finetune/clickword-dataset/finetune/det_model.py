"""Class-agnostic CenterNet glyph detector for the 310x155 clickword images."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

STRIDE = 4
IN_W, IN_H = 256, 128
SCALE = 256.0 / 310.0  # 310 -> 256, 155 -> 128 (uniform 0.8258)


def gaussian_radius(det_size, min_overlap=0.7):
    h, w = det_size
    a1 = 1; b1 = h + w; c1 = w * h * (1 - min_overlap) / (1 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 ** 2 - 4 * a1 * c1)); r1 = (b1 + sq1) / 2
    a2 = 4; b2 = 2 * (h + w); c2 = (1 - min_overlap) * w * h
    sq2 = math.sqrt(max(0.0, b2 ** 2 - 4 * a2 * c2)); r2 = (b2 + sq2) / 2
    a3 = 4 * min_overlap; b3 = -2 * min_overlap * (h + w); c3 = (min_overlap - 1) * w * h
    sq3 = math.sqrt(max(0.0, b3 ** 2 - 4 * a3 * c3)); r3 = (b3 + sq3) / 2
    return min(r1, r2, r3)


def draw_gaussian(hm, cx, cy, radius):
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    g = torch.exp(-((torch.arange(-radius, radius + 1, dtype=torch.float32)[:, None] ** 2 +
                     torch.arange(-radius, radius + 1, dtype=torch.float32)[None, :] ** 2) / (2 * sigma * sigma)))
    H, W = hm.shape
    x, y = int(cx), int(cy)
    l, r = min(x, radius), min(W - x, radius + 1)
    t, b = min(y, radius), min(H - y, radius + 1)
    if r + l <= 0 or b + t <= 0:
        return
    hm[y - t:y + b, x - l:x + r] = torch.maximum(hm[y - t:y + b, x - l:x + r],
                                                 g[radius - t:radius + b, radius - l:radius + r])


_GAUSS_CACHE = {}


def _gauss(radius):
    if radius not in _GAUSS_CACHE:
        d = 2 * radius + 1
        sigma = d / 6.0
        y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
        _GAUSS_CACHE[radius] = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    return _GAUSS_CACHE[radius]


def build_targets(boxes_batch, out_hw, device):
    """boxes_batch: list of (N,4) arrays/tensors in ORIGINAL 310x155 coordinates."""
    import numpy as np
    B = len(boxes_batch)
    H, W = out_hw
    hm_np = np.zeros((B, H, W), dtype=np.float32)
    wh_np = np.zeros((B, 2, H, W), dtype=np.float32)
    off_np = np.zeros((B, 2, H, W), dtype=np.float32)
    mask_np = np.zeros((B, 1, H, W), dtype=np.float32)
    for b in range(B):
        boxes = boxes_batch[b]
        if hasattr(boxes, "detach"):
            boxes = boxes.detach().cpu().numpy()
        for box in boxes:
            x1, y1, x2, y2 = [float(v) for v in box]
            x1s, y1s, x2s, y2s = x1 * SCALE, y1 * SCALE, x2 * SCALE, y2 * SCALE
            w, h = x2s - x1s, y2s - y1s
            if w <= 1 or h <= 1:
                continue
            cx, cy = (x1s + x2s) / 2.0 / STRIDE, (y1s + y2s) / 2.0 / STRIDE
            xi, yi = int(cx), int(cy)
            if not (0 <= xi < W and 0 <= yi < H):
                continue
            radius = max(1, int(gaussian_radius((h / STRIDE, w / STRIDE), 0.7)))
            g = _gauss(radius)
            l, r = min(xi, radius), min(W - xi, radius + 1)
            t, bt = min(yi, radius), min(H - yi, radius + 1)
            if r + l > 0 and bt + t > 0:
                hm_np[b, yi - t:yi + bt, xi - l:xi + r] = np.maximum(
                    hm_np[b, yi - t:yi + bt, xi - l:xi + r],
                    g[radius - t:radius + bt, radius - l:radius + r])
            wh_np[b, 0, yi, xi] = math.log(w)
            wh_np[b, 1, yi, xi] = math.log(h)
            off_np[b, 0, yi, xi] = cx - xi
            off_np[b, 1, yi, xi] = cy - yi
            mask_np[b, 0, yi, xi] = 1.0
    hm_t = torch.from_numpy(hm_np)[:, None].to(device)
    wh_t = torch.from_numpy(wh_np).to(device)
    off_t = torch.from_numpy(off_np).to(device)
    mask_t = torch.from_numpy(mask_np).to(device)
    return hm_t, wh_t, off_t, mask_t


def focal_loss(pred_logits, target):
    """CenterNet modified focal loss. pred_logits: (B,1,H,W) raw logits."""
    p = torch.sigmoid(pred_logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1.0).float()
    neg = 1.0 - pos
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * (p ** 2) * ((1 - target) ** 4) * neg
    num_pos = pos.sum().clamp_min(1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


class GlyphDetector(nn.Module):
    def __init__(self, backbone="resnet18.a1_in1k", feat_dim=128, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4))
        chs = self.backbone.feature_info.channels()
        self.lat = nn.ModuleList([nn.Conv2d(c, feat_dim, 1) for c in chs])
        self.head = nn.Sequential(nn.Conv2d(feat_dim, feat_dim, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(feat_dim, feat_dim, 3, padding=1), nn.ReLU(inplace=True))
        self.hm = nn.Conv2d(feat_dim, 1, 1)
        self.wh = nn.Conv2d(feat_dim, 2, 1)
        self.off = nn.Conv2d(feat_dim, 2, 1)
        nn.init.constant_(self.hm.bias, -4.0)
        nn.init.constant_(self.wh.bias, math.log(28.0))
        nn.init.zeros_(self.off.bias)

    def forward(self, x):
        feats = self.backbone(x)
        p = self.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            p = F.interpolate(p, size=feats[i].shape[-2:], mode="nearest") + self.lat[i](feats[i])
        p = self.head(p)
        return self.hm(p), self.wh(p), self.off(p)


@torch.no_grad()
def decode(pred, topk=4, thresh=0.15, max_det=4):
    """pred = (hm_logit (B,1,H,W), wh (B,2,H,W), off (B,2,H,W)).
    Returns list of per-image dict: boxes (K,4) original 310x155 coords, scores (K,)."""
    hm_logit, wh, off = pred
    hm = torch.sigmoid(hm_logit)
    hmax = F.max_pool2d(hm, 3, stride=1, padding=1)
    keep = (hm == hmax).float() * hm
    B, _, H, W = hm.shape
    flat = keep.view(B, -1)
    scores, idx = flat.topk(min(topk, flat.shape[1]), dim=1)
    out = []
    for b in range(B):
        boxes, scs = [], []
        for s, i in zip(scores[b].tolist(), idx[b].tolist()):
            if s < thresh or len(boxes) >= max_det:
                continue
            y, x = i // W, i % W
            ox, oy = off[b, 0, y, x].item(), off[b, 1, y, x].item()
            cx = (x + ox) * STRIDE
            cy = (y + oy) * STRIDE
            w = math.exp(wh[b, 0, y, x].item())
            h = math.exp(wh[b, 1, y, x].item())
            # back to original image coords
            x1 = (cx - w / 2) / SCALE; y1 = (cy - h / 2) / SCALE
            x2 = (cx + w / 2) / SCALE; y2 = (cy + h / 2) / SCALE
            boxes.append([x1, y1, x2, y2]); scs.append(s)
        out.append({"boxes": torch.tensor(boxes) if boxes else torch.zeros(0, 4), "scores": torch.tensor(scs)})
    return out
