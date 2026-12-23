"""Ensemble inference from ONNX models (onnxruntime), same preprocessing as predict.py.

python predict_onnx.py --models models/onnx/*.onnx [--tta] -- path/to/image.jpg [dir ...]
"""
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from common import N_POS, TTA_OPS, CharwordDataset, apply_tta, decode, load_image

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", required=True)
p.add_argument("--tta", action="store_true")
p.add_argument("inputs", nargs="+")
args = p.parse_args()

paths = []
for inp in map(Path, args.inputs):
    paths += sorted(inp.rglob("*.jpg")) + sorted(inp.rglob("*.png")) if inp.is_dir() else [inp]
images = [load_image(pth) for pth in paths]


def to_tensor(imgs, size):
    ds = CharwordDataset(imgs, torch.zeros(len(imgs), N_POS, dtype=torch.long), size, train=False)
    return torch.stack([ds[j][0] for j in range(len(ds))]).numpy()


sessions = []
for m in args.models:
    sess = ort.InferenceSession(m, providers=["CPUExecutionProvider"])
    shape = sess.get_inputs()[0].shape
    sessions.append((sess, int(shape[2]), int(shape[3])))

ops = TTA_OPS if args.tta else [{}]
probs = 0
for sess, h, w in sessions:
    mp = 0
    for op in ops:
        x = to_tensor(apply_tta(images, op), (h, w))
        mp = mp + sess.run(None, {"images": x})[0]
    probs = probs + mp / len(ops)
probs = probs / len(sessions)

for pth, pr in zip(paths, probs):
    conf = np.prod(pr.max(-1))
    print(f"{pth}\t{decode(pr.argmax(-1))}\t{conf:.4f}")
