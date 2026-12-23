"""Assemble the deployment ensemble into models/ and write models/manifest.json.

Deployment ensemble (12 checkpoints):
  - final_r18_80x240 fold0..4  : CV models trained on corrected labels (held-out clean estimate)
  - screen_r18_64x192 fold0..4 : CV models, different resolution/seed for diversity
  - final_full_r18_80x240      : trained on all 5071 samples (incl. test), seed 1
  - final_full_r34_64x192      : ResNet34, trained on all 5071 samples, seed 2

python assemble_models.py
"""
import hashlib
import json
import shutil
from pathlib import Path

import torch

from common import ROOT

MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
entries = []


def add(src, name, role, note=""):
    src = Path(src)
    if not src.exists():
        raise FileNotFoundError(src)
    dst = MODELS / name
    shutil.copy2(src.resolve() if src.is_symlink() else src, dst)
    ckpt = torch.load(dst, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
    entries.append({
        "file": name, "role": role, "note": note,
        "arch": cfg["arch"], "h": cfg["h"], "w": cfg["w"], "fold": cfg["fold"],
        "seed": cfg["seed"], "epochs": cfg["epochs"], "epoch_saved": ckpt.get("epoch"),
        "source": str(src.relative_to(ROOT)), "sha256_16": sha,
    })
    print(f"copied {dst.name} <- {src.relative_to(ROOT)}")


# Clean-label CV models (ResNet18 @ 80x240)
for f in range(5):
    add(ROOT / f"runs/final_r18_80x240/fold{f}/best.pt", f"r18_80x240_fold{f}.pt", "cv_clean",
        "trained on corrected labels; held-out fold val + ensemble test evaluated")
# Screening CV models (ResNet18 @ 64x192) for resolution diversity
for f in range(5):
    add(ROOT / f"runs/screen_r18_64x192/fold{f}/best.pt", f"r18_64x192_fold{f}.pt", "cv_screen",
        "screening CV model; different resolution; not trained on test")
# Full-data models (incl. test) for deployment
add(ROOT / "runs/final_full_r18_80x240/full/best.pt", "r18_80x240_full_s1.pt", "full_data",
    "trained on all 5071 samples; cannot be tested on held-out split")
add(ROOT / "runs/final_full_r34_64x192/full/best.pt", "r34_64x192_full_s2.pt", "full_data",
    "ResNet34, trained on all 5071 samples; cannot be tested on held-out split")

(MODELS / "manifest.json").write_text(json.dumps(entries, indent=1, ensure_ascii=False))
print(f"wrote {MODELS / 'manifest.json'} ({len(entries)} models)")
