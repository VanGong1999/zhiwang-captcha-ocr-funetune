"""python predict.py --models models/*.pt [--tta] -- path/to/image.jpg [dir ...]"""
import argparse
from pathlib import Path

import torch

from common import decode, device, load_checkpoint, load_image, predict_probs, predict_probs_tta

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", required=True)
p.add_argument("--tta", action="store_true", help="average over light geometric test-time augmentations")
p.add_argument("inputs", nargs="+")
args = p.parse_args()

paths = []
for inp in map(Path, args.inputs):
    paths += sorted(inp.rglob("*.jpg")) + sorted(inp.rglob("*.png")) if inp.is_dir() else [inp]
images = [load_image(pth) for pth in paths]

dev = device()
probs = 0
fn = predict_probs_tta if args.tta else predict_probs
for m in args.models:
    model, cfg = load_checkpoint(m, dev)
    probs = probs + fn(model, images, (cfg["h"], cfg["w"]), dev)
probs = probs / len(args.models)

for pth, pr in zip(paths, probs):
    conf = pr.max(-1).values.prod().item()
    print(f"{pth}\t{decode(pr.argmax(-1))}\t{conf:.4f}")
