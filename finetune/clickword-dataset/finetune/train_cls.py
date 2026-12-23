"""Train a glyph crop classifier (closed-set 487 Chinese chars)."""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from timm.utils import ModelEmaV3

from common_cls import (ROOT, SPLITS, CropDataset, build_model, build_vocab, device, load_checkpoint,
                        load_crops, load_rows, predict_probs)

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--arch", default="resnet18.a1_in1k")
p.add_argument("--epochs", type=int, default=25)
p.add_argument("--bs", type=int, default=128)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--head-lr-mult", type=float, default=5.0)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--smoothing", type=float, default=0.1)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--ema", type=float, default=0.998)
p.add_argument("--size", type=int, default=64)
p.add_argument("--margin", type=float, default=0.15)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--subset", type=int, default=0, help="debug: limit train samples")
args = p.parse_args()


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def main():
    seed_all(args.seed)
    dev = device()
    rows = load_rows()
    chars, stoi = load_vocab_safe(rows)
    splits = json.loads(SPLITS.read_text())
    by_id = {r["id"]: r for r in rows}

    def rows_for(ids):
        return [by_id[i] for i in ids]

    tr_rows, va_rows, te_rows = rows_for(splits["train"]), rows_for(splits["val"]), rows_for(splits["test"])
    if args.subset:
        tr_rows = tr_rows[:args.subset]
    tr_crops, tr_y, tr_sid, tr_chars = load_crops(tr_rows, args.size, args.margin)
    va_crops, va_y, va_sid, va_chars = load_crops(va_rows, args.size, args.margin)
    te_crops, te_y, te_sid, te_chars = load_crops(te_rows, args.size, args.margin)
    tr_y = np.array([stoi[c] for c in tr_chars], dtype=np.int64)
    va_y = np.array([stoi[c] for c in va_chars], dtype=np.int64)
    te_y = np.array([stoi[c] for c in te_chars], dtype=np.int64)
    print(f"train={len(tr_y)} val={len(va_y)} test={len(te_y)} classes={len(chars)} device={dev}", flush=True)

    loader = torch.utils.data.DataLoader(
        CropDataset(tr_crops, tr_y, train=True, size=args.size), batch_size=args.bs, shuffle=True,
        drop_last=True, num_workers=args.workers, persistent_workers=args.workers > 0)

    model = build_model(args.arch, len(chars), pretrained=True, drop=args.drop).to(dev)
    ema = ModelEmaV3(model, decay=args.ema, use_warmup=True)

    def make_opt(m):
        params = list(m.named_parameters())
        head_names = [n for n, _ in params if "head" in n or "fc" in n or "classifier" in n]
        head, body = [], []
        for n, prm in params:
            (head if n in head_names else body).append(prm)
        return torch.optim.AdamW([
            {"params": body, "lr": args.lr},
            {"params": head, "lr": args.lr * args.head_lr_mult},
        ], weight_decay=args.wd)

    opt = make_opt(model)
    total = args.epochs * len(loader)
    warmup = min(3, args.epochs // 4) * len(loader)
    base_lrs = [g["lr"] for g in opt.param_groups]
    crit = nn.CrossEntropyLoss(label_smoothing=args.smoothing)

    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**vars(args), "num_classes": len(chars)}
    best, log, step = -1.0, [], 0

    def evaluate(m, crops, y):
        probs = predict_probs(m, crops, args.size, dev)
        pred = probs.argmax(-1).numpy()
        acc = (pred == y).mean().item()
        # group by sample: 3/3 accuracy
        return probs, acc, pred

    for epoch in range(args.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for x, y in loader:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            scale = step / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * scale
            logits = model(x)
            loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model, step=step)
            run_loss += loss.item()
            step += 1
        entry = {"epoch": epoch, "loss": round(run_loss / len(loader), 4), "sec": round(time.time() - t0, 1)}
        ema_model = ema.module.eval()
        vprobs, vacc, vpred = evaluate(ema_model, va_crops, va_y)
        vloss = nn.functional.nll_loss(vprobs.clamp_min(1e-9).log(), torch.from_numpy(va_y)).item()
        entry.update(val_acc=round(vacc, 5), val_loss=round(vloss, 4))
        if vacc > best:
            best = vacc
            torch.save({"cfg": cfg, "state_dict": ema_model.state_dict(), "epoch": epoch}, out_dir / "best.pt")
            torch.save({"chars": va_chars, "y": va_y, "probs": vprobs, "sid": va_sid}, out_dir / "val_probs.pt")
        log.append(entry)
        print(json.dumps(entry), flush=True)
        (out_dir / "log.json").write_text(json.dumps({"cfg": cfg, "log": log}, indent=1))

    final, _ = load_checkpoint(out_dir / "best.pt", dev)
    tprobs, tacc, tpred = evaluate(final, te_crops, te_y)
    torch.save({"chars": te_chars, "y": te_y, "probs": tprobs, "sid": te_sid}, out_dir / "test_probs.pt")
    summary = {"best_val_acc": best, "test_char_acc": tacc}
    print("SUMMARY", json.dumps(summary), flush=True)
    log_path = out_dir / "log.json"
    data = json.loads(log_path.read_text())
    data["summary"] = summary
    log_path.write_text(json.dumps(data, indent=1))


def load_vocab_safe(rows):
    from common_cls import VOCAB_FILE, build_vocab, load_vocab
    if not VOCAB_FILE.exists():
        build_vocab(rows)
    return load_vocab()


if __name__ == "__main__":
    main()
