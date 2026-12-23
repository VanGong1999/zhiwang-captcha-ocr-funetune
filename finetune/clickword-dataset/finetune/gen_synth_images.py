"""Generate synthetic full captcha images for detector training (memmap arrays)."""
import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np

from synth import SynthGenerator, load_sprite_bank, load_vocab

_GEN = None
_ARGS = None


def _init(args):
    global _GEN, _ARGS
    _ARGS = args
    bank = load_sprite_bank()
    _GEN = SynthGenerator(bank=bank)


def _work(task):
    shard_id, seed, n_images = task
    rng = random.Random(seed)
    gen = _GEN
    out = Path(_ARGS.out)
    imgs = np.empty((n_images, 155, 310, 3), dtype=np.uint8)
    boxes = np.empty((n_images, 4, 4), dtype=np.float32)
    chars = np.empty((n_images, 4), dtype=np.uint16)
    hidden = np.empty(n_images, dtype=np.int8)
    for i in range(n_images):
        s = gen.sample(rng)
        imgs[i] = s["image"]
        boxes[i] = np.array(s["boxes"], dtype=np.float32)
        chars[i] = [gen.char_to_idx[c] for c in s["chars"]]
        hidden[i] = s["hidden"]
    np.save(out / f"img_s{shard_id}.npy", imgs)
    np.save(out / f"box_s{shard_id}.npy", boxes)
    np.save(out / f"char_s{shard_id}.npy", chars)
    np.save(out / f"hid_s{shard_id}.npy", hidden)
    return shard_id, n_images


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-images", type=int, default=30000)
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "synth_images"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--shard-images", type=int, default=1000)
    p.add_argument("--seed", type=int, default=777)
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    n_shards = (args.n_images + args.shard_images - 1) // args.shard_images
    tasks = []; left = args.n_images
    for i in range(n_shards):
        ni = min(args.shard_images, left); left -= ni
        tasks.append((i, args.seed + i * 1000, ni))
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for sid, n in pool.imap_unordered(_work, tasks):
            print(f"shard {sid} done {round(time.time()-t0,1)}s", flush=True)
    for name, dt in [("img", np.uint8), ("box", np.float32), ("char", np.uint16), ("hid", np.int8)]:
        arr = np.concatenate([np.load(out / f"{name}_s{i}.npy") for i in range(n_shards)])
        np.save(out / f"{name}.npy", arr)
        for i in range(n_shards):
            (out / f"{name}_s{i}.npy").unlink(missing_ok=True)
    print("done", args.n_images, "images in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
