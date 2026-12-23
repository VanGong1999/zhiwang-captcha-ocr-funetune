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

from common import (ROOT, SPLITS, CharwordDataset, DigitNet, device, encode, image_path, load_checkpoint,
                    load_image, load_rows, predict_probs)

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--arch", default="resnet34.a1_in1k")
p.add_argument("--fold", type=int, default=0, help="-1 = train on all non-test data")
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--bs", type=int, default=64)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--head-lr-mult", type=float, default=5.0)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--smoothing", type=float, default=0.1)
p.add_argument("--drop", type=float, default=0.2)
p.add_argument("--ema", type=float, default=0.998)
p.add_argument("--h", type=int, default=80)
p.add_argument("--w", type=int, default=240)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--workers", type=int, default=6)
p.add_argument("--exclude", default=None, help="json list of ids to drop from training")
p.add_argument("--relabel", default=None, help="json {id: text} label corrections")
p.add_argument("--with-test", action="store_true", help="also train on the held-out test set (final model only)")
args = p.parse_args()


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def evaluate(model, images, labels, size, dev):
    probs = predict_probs(model, images, size, dev)
    pred = probs.argmax(-1)
    correct = pred == labels
    return probs, correct.all(1).float().mean().item(), correct.float().mean().item()


def main():
    seed_all(args.seed)
    dev = device()
    size = (args.h, args.w)
    splits = json.loads(SPLITS.read_text())
    test_ids = set(splits["test"])
    exclude = set(json.loads(Path(args.exclude).read_text())) if args.exclude else set()
    relabel = json.loads(Path(args.relabel).read_text()) if args.relabel else {}
    rows = load_rows()
    for r in rows:
        r["text"] = relabel.get(r["id"], r["text"])

    def in_train(r):
        if r["id"] in exclude:
            return False
        if r["id"] in test_ids:
            return args.with_test
        return args.fold < 0 or splits["folds"][r["id"]] != args.fold

    train_rows = [r for r in rows if in_train(r)]
    val_rows = [r for r in rows if args.fold >= 0 and r["id"] not in test_ids and splits["folds"][r["id"]] == args.fold]
    test_rows = [r for r in rows if r["id"] in test_ids]

    def materialize(rs):
        imgs = [load_image(image_path(r["id"])) for r in rs]
        labels = torch.stack([encode(r["text"]) for r in rs]) if rs else torch.zeros(0, 4, dtype=torch.long)
        return imgs, labels

    tr_imgs, tr_labels = materialize(train_rows)
    va_imgs, va_labels = materialize(val_rows)
    te_imgs, te_labels = materialize(test_rows)
    print(f"train={len(train_rows)} val={len(val_rows)} test={len(test_rows)} device={dev}", flush=True)

    loader = torch.utils.data.DataLoader(
        CharwordDataset(tr_imgs, tr_labels, size, train=True), batch_size=args.bs, shuffle=True,
        drop_last=True, num_workers=args.workers, persistent_workers=args.workers > 0)

    model = DigitNet(args.arch, pretrained=True, drop=args.drop).to(dev)
    model = model.to(memory_format=torch.channels_last)
    ema = ModelEmaV3(model, decay=args.ema, use_warmup=True)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.lr * args.head_lr_mult},
    ], weight_decay=args.wd)
    total = args.epochs * len(loader)
    warmup = 3 * len(loader)
    base_lrs = [g["lr"] for g in opt.param_groups]
    crit = nn.CrossEntropyLoss(label_smoothing=args.smoothing)

    out_dir = ROOT / "runs" / args.name / (f"fold{args.fold}" if args.fold >= 0 else "full")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {k: v for k, v in vars(args).items()}
    best, log, step = (-1.0, math.inf), [], 0

    for epoch in range(args.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for x, y in loader:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            scale = step / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * scale
            loss = crit(model(x).reshape(-1, 10), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model, step=step)
            run_loss += loss.item()
            step += 1

        entry = {"epoch": epoch, "loss": run_loss / len(loader), "sec": round(time.time() - t0, 1)}
        ema_model = ema.module.eval()
        if val_rows:
            vprobs, vacc, vchar = evaluate(ema_model, va_imgs, va_labels, size, dev)
            vloss = nn.functional.nll_loss(vprobs.clamp_min(1e-9).log().reshape(-1, 10), va_labels.reshape(-1)).item()
            entry.update(val_acc=vacc, val_char=vchar, val_nll=vloss)
            if (vacc, -vloss) > (best[0], -best[1]):
                best = (vacc, vloss)
                torch.save({"cfg": cfg, "state_dict": ema_model.state_dict(), "epoch": epoch}, out_dir / "best.pt")
                torch.save({"ids": [r["id"] for r in val_rows], "probs": vprobs}, out_dir / "val_probs.pt")
        log.append(entry)
        print(json.dumps(entry), flush=True)

    torch.save({"cfg": cfg, "state_dict": ema.module.state_dict(), "epoch": args.epochs - 1}, out_dir / "last.pt")
    if not val_rows:
        (out_dir / "best.pt").unlink(missing_ok=True)
        (out_dir / "best.pt").symlink_to("last.pt")

    final, _ = load_checkpoint(out_dir / "best.pt", dev)
    tprobs, tacc, tchar = evaluate(final, te_imgs, te_labels, size, dev)
    torch.save({"ids": [r["id"] for r in test_rows], "probs": tprobs}, out_dir / "test_probs.pt")
    summary = {"best_val_acc": best[0], "test_acc": tacc, "test_char": tchar}
    if args.with_test:
        summary["note"] = "test set was used for training; test_acc is not a held-out estimate"
    print("SUMMARY", json.dumps(summary), flush=True)
    (out_dir / "log.json").write_text(json.dumps({"cfg": cfg, "summary": summary, "log": log}, indent=1))


if __name__ == "__main__":
    main()
