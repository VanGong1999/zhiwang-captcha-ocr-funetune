"""Train 487-class glyph classifier on real (corrected) + synthetic crops."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import timm
from timm.utils import ModelEmaV3

from data_cls import (ROOT, SPLITS, CombinedCropDataset, load_corrected, load_real_crops, load_vocab,
                      predict_probs, worker_init)

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--arch", default="resnet18.a1_in1k")
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--bs", type=int, default=256)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--head-lr-mult", type=float, default=5.0)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--smoothing", type=float, default=0.1)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--ema", type=float, default=0.998)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--workers", type=int, default=8)
p.add_argument("--synth-dir", default=str(ROOT / "synth_crops"))
p.add_argument("--synth-max", type=int, default=0, help="0 = all synth crops")
p.add_argument("--synth-repeat", type=int, default=1)
p.add_argument("--real-weight", type=int, default=1)
p.add_argument("--decoy-min", type=float, default=0.90, help="min template score to include decoy crops")
p.add_argument("--no-synth", action="store_true")
p.add_argument("--no-decoy", action="store_true")
args = p.parse_args()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def build_model(arch, num_classes, pretrained=True, drop=0.2):
    return timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, drop_rate=drop)


def group_sample_acc(probs, labels, sample_ids):
    """All-3-correct rate grouping consecutive 3 crops per sample."""
    pred = probs.argmax(-1).numpy()
    ok = (pred == labels)
    return float(ok.reshape(-1, 3).all(1).mean())


def main():
    seed_all(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    chars, stoi = load_vocab()
    n_cls = len(chars)
    splits = json.loads(SPLITS.read_text())
    recs = load_corrected()
    by_id = {r["id"]: r for r in recs}
    tr = [by_id[i] for i in splits["train"]]
    va = [by_id[i] for i in splits["val"]]
    te = [by_id[i] for i in splits["test"]]
    decoy_min = None if args.no_decoy else args.decoy_min
    tr_crops, tr_y, tr_ids = load_real_crops(tr, stoi, include_decoy_min_score=decoy_min)
    va_crops, va_y, va_ids = load_real_crops(va, stoi)
    te_crops, te_y, te_ids = load_real_crops(te, stoi)
    syn_crops = syn_y = None
    if not args.no_synth:
        sd = Path(args.synth_dir)
        if args.synth_max and args.synth_max < len(np.load(sd / "labels.npy")):
            # write a subset file once so workers can memmap it lazily
            sub_labels = sd / f"labels_sub{args.synth_max}_{args.seed}.npy"
            sub_crops = sd / f"crops_sub{args.synth_max}_{args.seed}.npy"
            if not sub_crops.exists():
                y_all = np.load(sd / "labels.npy")
                sel = np.random.RandomState(args.seed).choice(len(y_all), args.synth_max, replace=False)
                x_all = np.load(sd / "crops.npy", mmap_mode="r")
                np.save(sub_crops, np.ascontiguousarray(x_all[sel]))
                np.save(sub_labels, y_all[sel])
            syn_crops = str(sub_crops); syn_y = np.load(sub_labels)
        else:
            syn_crops = str(sd / "crops.npy"); syn_y = np.load(sd / "labels.npy")
    # real train crops to a memmap file (avoids pickling large arrays into each worker)
    real_cache_dir = ROOT / "real_cache"; real_cache_dir.mkdir(exist_ok=True)
    real_crops_path = real_cache_dir / "train_crops.npy"
    real_labels_path = real_cache_dir / "train_labels.npy"
    if not real_crops_path.exists() or not real_labels_path.exists():
        np.save(real_crops_path, tr_crops); np.save(real_labels_path, tr_y)
    tr_crops_path = str(real_crops_path); tr_y = np.load(real_labels_path)
    print(f"real train={len(tr_y)} val={len(va_y)} test={len(te_y)} synth={0 if syn_y is None else len(syn_y)} classes={n_cls}", flush=True)

    ds = CombinedCropDataset(tr_crops_path, tr_y, syn_crops, syn_y, train=True,
                             synth_repeat=args.synth_repeat, real_weight=args.real_weight)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, drop_last=True,
                                         num_workers=args.workers, persistent_workers=args.workers > 0,
                                         worker_init_fn=worker_init)

    model = build_model(args.arch, n_cls, True, args.drop).to(dev)
    ema = ModelEmaV3(model, decay=args.ema, use_warmup=True)
    params = list(model.named_parameters())
    head = [prm for n, prm in params if any(k in n for k in ("head", "fc", "classifier"))]
    body = [prm for n, prm in params if not any(k in n for k in ("head", "fc", "classifier"))]
    opt = torch.optim.AdamW([{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * args.head_lr_mult}], weight_decay=args.wd)
    total = args.epochs * len(loader)
    warmup = min(3, max(1, args.epochs // 4)) * len(loader)
    base_lrs = [g["lr"] for g in opt.param_groups]
    crit = nn.CrossEntropyLoss(label_smoothing=args.smoothing)

    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "num_classes": n_cls}
    best, log, step = -1.0, [], 0

    for epoch in range(args.epochs):
        model.train(); t0 = time.time(); run_loss = 0.0
        for x, y in loader:
            x = x.to(dev, non_blocking=True); y = y.to(dev, non_blocking=True)
            scale = step / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * scale
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); ema.update(model, step=step)
            run_loss += loss.item(); step += 1
        dt = time.time() - t0
        em = ema.module.eval()
        vp = predict_probs(em, va_crops, dev)
        vacc = float((vp.argmax(1).numpy() == va_y).mean())
        v3 = group_sample_acc(vp, va_y, va_ids)
        entry = {"epoch": epoch, "loss": round(run_loss / len(loader), 4), "sec": round(dt, 1),
                 "val_acc": round(vacc, 5), "val_3of3": round(v3, 5)}
        if vacc > best:
            best = vacc
            torch.save({"cfg": cfg, "state_dict": em.state_dict(), "epoch": epoch}, out_dir / "best.pt")
            np.save(out_dir / "val_probs.npy", vp.numpy())
        log.append(entry)
        print(json.dumps(entry), flush=True)
        (out_dir / "log.json").write_text(json.dumps({"cfg": cfg, "log": log}, indent=1))

    ckpt = torch.load(out_dir / "best.pt", map_location="cpu", weights_only=False)
    m = build_model(args.arch, n_cls, False, args.drop)
    m.load_state_dict(ckpt["state_dict"]); m.to(dev).eval()
    tp = predict_probs(m, te_crops, dev)
    tacc = float((tp.argmax(1).numpy() == te_y).mean())
    t3 = group_sample_acc(tp, te_y, te_ids)
    np.save(out_dir / "test_probs.npy", tp.numpy())
    summary = {"best_val_acc": best, "test_acc": tacc, "test_3of3": t3}
    print("SUMMARY", json.dumps(summary), flush=True)
    d = json.loads((out_dir / "log.json").read_text()); d["summary"] = summary
    (out_dir / "log.json").write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
