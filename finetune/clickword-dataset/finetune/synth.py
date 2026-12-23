"""Synthetic AJ-Captcha clickWord generator replicating CNKI's exact generator.

Font: WenQuanZhengHei.ttf, 25px bold-ish (stroke ~0.25px), rotation angle uniform integer
[-45, 44] about the baseline-left anchor, random RGB color (1..254), 4 distinct chars placed
in x-slices (anchors: [13,50), [74,112), [136,174), [198,236); y baseline in [25,130)),
composited onto one of the fixed background images. One of chars 0..2 is hidden.
"""
import json
import pickle
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
FONT_PATH = DATASET / "fonts" / "WenQuanZhengHei.ttf"
BG_DIR = DATASET / "backgrounds"
SPRITE_FILE = ROOT / "sprite_bank.pkl"

W, H = 310, 155
FONT_SIZE = 25
SCALE = 4
CANVAS = 320
OX, OY = 120, 200  # anchor (baseline-left) in 4x canvas
ANGLE_MIN, ANGLE_MAX = -45, 45  # Java getRandomInt(-45, 45) -> -45..44

# slice anchor ranges [lo, hi) exactly as AJ-Captcha randomWordPoint()
SLICE_X = [(13, 50), (74, 112), (136, 174), (198, 236)]
Y_RANGE = (25, 130)

_FONT = None


def get_font():
    global _FONT
    if _FONT is None:
        _FONT = ImageFont.truetype(str(FONT_PATH), FONT_SIZE * SCALE)
    return _FONT


def render_sprite_4x_stroke(ch, angle, stroke_width=1):
    """Render one glyph at 4x, rotate about anchor, downsample to 1x.

    Returns (alpha uint8 (80,80), atom) where anchor in the 80x80 sprite is (OX//SCALE, OY//SCALE).
    """
    font = get_font()
    img = Image.new("L", (CANVAS, CANVAS), 0)
    ImageDraw.Draw(img).text((OX, OY), ch, font=font, fill=255, anchor="ls",
                             stroke_width=stroke_width, stroke_fill=255)
    img = img.rotate(angle, center=(OX, OY), resample=Image.BICUBIC)
    img = img.resize((CANVAS // SCALE, CANVAS // SCALE), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _render_chunk(args):
    chars, angle = args
    # reuse per-process font
    out = {}
    for ch in chars:
        a = render_sprite_4x_stroke(ch, angle)
        ys, xs = np.where(a > 8)
        if len(xs) == 0:
            out[(ch, angle)] = None
            continue
        x1, x2, y1, y2 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        # offsets relative to anchor (in 1x sprite pixel coords)
        ax, ay = OX // SCALE, OY // SCALE
        out[(ch, angle)] = (a[y1:y2, x1:x2].copy(), x1 - ax, y1 - ay, x2 - ax, y2 - ay)
    return out


def build_sprite_bank(chars, workers=10):
    from multiprocessing import Pool
    angles = list(range(ANGLE_MIN, ANGLE_MAX))
    chunks = []
    for a in angles:
        for i in range(0, len(chars), 40):
            chunks.append((chars[i:i + 40], a))
    bank = {}
    with Pool(workers) as pool:
        for i, part in enumerate(pool.imap_unordered(_render_chunk, chunks, chunksize=1)):
            bank.update(part)
    with open(SPRITE_FILE, "wb") as f:
        pickle.dump(bank, f, protocol=4)
    return bank


def load_sprite_bank():
    with open(SPRITE_FILE, "rb") as f:
        return pickle.load(f)


def load_backgrounds():
    return {name: np.asarray(Image.open(BG_DIR / f"{name}.png").convert("RGB"))
            for name in ["bg6", "bg8", "bg9"]}


def load_vocab():
    return json.loads((ROOT / "vocab.json").read_text())["chars"]


class SynthGenerator:
    def __init__(self, bank=None, backgrounds=None, vocab=None, extra_backgrounds=None):
        self.bank = bank if bank is not None else load_sprite_bank()
        self.bgs = backgrounds if backgrounds is not None else load_backgrounds()
        self.bg_names = sorted(self.bgs.keys())
        self.vocab = vocab if vocab is not None else load_vocab()
        self.extra_bgs = extra_backgrounds or []
        self.char_to_idx = {c: i for i, c in enumerate(self.vocab)}

    def sample(self, rng, bg=None, n_chars=4, return_mask=False):
        """Generate one synthetic captcha image.

        Returns dict: image uint8 (H,W,3), boxes list of 4 [x1,y1,x2,y2] floats (ints),
        chars list of 4, hidden int, words list of 3, word_boxes list of 3, bg name.
        """
        if bg is None:
            if self.extra_bgs and rng.random() < 0.35:
                bg = rng.choice(self.extra_bgs)
                bg_name = "extra"
            else:
                bg_name = rng.choice(self.bg_names)
                bg = self.bgs[bg_name]
        else:
            bg_name = "given"
        base = np.asarray(bg, dtype=np.float32)
        chars = rng.sample(self.vocab, n_chars)
        canvas = base.copy()
        full_alpha = np.zeros((H, W), dtype=np.float32) if return_mask else None
        boxes, colors = [], []
        for i, ch in enumerate(chars):
            if i == 0:
                x = rng.randrange(*SLICE_X[0])
            else:
                x = rng.randrange(*SLICE_X[i])
            y = rng.randrange(*Y_RANGE)
            angle = rng.randrange(ANGLE_MIN, ANGLE_MAX)
            color = (rng.randrange(1, 255), rng.randrange(1, 255), rng.randrange(1, 255))
            sprite, bx1, by1, bx2, by2 = self.bank[(ch, angle)]
            alpha = sprite.astype(np.float32) / 255.0
            # place anchor at (x, y)
            px, py = x + bx1, y + by1
            sh, sw = alpha.shape
            # clip to canvas
            x0c, y0c = max(0, px), max(0, py)
            x1c, y1c = min(W, px + sw), min(H, py + sh)
            if x1c <= x0c or y1c <= y0c:
                boxes.append([x, y, x + 1, y + 1]); colors.append(color)
                continue
            a = alpha[y0c - py:y1c - py, x0c - px:x1c - px]
            roi = canvas[y0c:y1c, x0c:x1c]
            col = np.array(color, dtype=np.float32)
            canvas[y0c:y1c, x0c:x1c] = roi * (1.0 - a[..., None]) + col[None, None, :] * a[..., None]
            if full_alpha is not None:
                full_alpha[y0c:y1c, x0c:x1c] = np.maximum(full_alpha[y0c:y1c, x0c:x1c], a)
            # tight box = bbox of visible alpha (threshold ~ 0.06)
            ys, xs = np.where(a > 0.06)
            if len(xs) == 0:
                boxes.append([x, y, x + 1, y + 1])
            else:
                boxes.append([float(x0c + xs.min()), float(y0c + ys.min()),
                              float(x0c + xs.max() + 1), float(y0c + ys.max() + 1)])
            colors.append(color)
        hidden = rng.randrange(0, 3)  # Java getRandomInt(1, 4)-1 -> 0,1,2
        words = [chars[i] for i in range(4) if i != hidden]
        word_boxes = [boxes[i] for i in range(4) if i != hidden]
        out = {
            "image": np.clip(canvas + 0.5, 0, 255).astype(np.uint8),
            "boxes": boxes, "chars": chars, "hidden": hidden,
            "words": words, "word_boxes": word_boxes, "bg": bg_name, "colors": colors,
        }
        if return_mask:
            out["mask"] = full_alpha
        return out


if __name__ == "__main__":
    import time
    vocab = load_vocab()
    t0 = time.time()
    print("building sprite bank for", len(vocab), "chars ...", flush=True)
    bank = build_sprite_bank(vocab)
    print("built", len(bank), "sprites in", round(time.time() - t0, 1), "s", flush=True)
