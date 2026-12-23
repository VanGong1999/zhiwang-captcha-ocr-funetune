"""Generate synthetic classifier crops matching the real data pipeline."""
import argparse
import random
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
from PIL import Image

from common_cls import ROOT, crop_box
from synth import SynthGenerator, load_sprite_bank, load_vocab

_GEN = None
_STOI = None
_ARGS = None


def _init(args):
    global _GEN, _STOI, _ARGS
    _ARGS = args
    bank = load_sprite_bank()
    _GEN = SynthGenerator(bank=bank)
    _STOI = _GEN.char_to_idx


def _work(task):
    shard_id, seed, n_images = task
    rng = random.Random(seed)
    gen = _GEN
    n = n_images * 4
    crops = np.empty((n, _ARGS.size, _ARGS.size, 3), dtype=np.uint8)
    labels = np.empty(n, dtype=np.uint16)
    groups = np.empty(n, dtype=np.uint32)
    k = 0
    for gi in range(n_images):
        out = gen.sample(rng)
        im = Image.fromarray(out["image"])
        for b, ch in zip(out["boxes"], out["chars"]):
            d = {"x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
            crops[k] = crop_box(im, d, margin=_ARGS.margin, out_size=_ARGS.size)
            labels[k] = _STOI[ch]
            groups[k] = shard_id * n_images + gi
            k += 1
    out_dir = Path(_ARGS.out)
    np.save(out_dir / f"crops_s{shard_id}.npy", crops)
    np.save(out_dir / f"labels_s{shard_id}.npy", labels)
    np.save(out_dir / f"groups_s{shard_id}.npy", groups)
    return shard_id, n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-images", type=int, default=20000)
    p.add_argument("--out", default=str(ROOT / "synth_crops"))
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--margin", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard-images", type=int, default=1000)
    args = p.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (args.n_images + args.shard_images - 1) // args.shard_images
    tasks = []
    left = args.n_images
    for i in range(n_shards):
        ni = min(args.shard_images, left)
        left -= ni
        tasks.append((i, args.seed + i * 1000, ni))
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for sid, n in pool.imap_unordered(_work, tasks):
            print(f"shard {sid} done ({n} crops) {round(time.time()-t0,1)}s", flush=True)
    # merge shards
    crops = np.concatenate([np.load(out_dir / f"crops_s{i}.npy") for i in range(n_shards)])
    labels = np.concatenate([np.load(out_dir / f"labels_s{i}.npy") for i in range(n_shards)])
    groups = np.concatenate([np.load(out_dir / f"groups_s{i}.npy") for i in range(n_shards)])
    np.save(out_dir / "crops.npy", crops)
    np.save(out_dir / "labels.npy", labels)
    np.save(out_dir / "groups.npy", groups)
    for i in range(n_shards):
        for f in ["crops", "labels", "groups"]:
            (out_dir / f"{f}_s{i}.npy").unlink(missing_ok=True)
    print("merged", crops.shape, "in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
