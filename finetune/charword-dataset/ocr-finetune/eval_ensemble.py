"""Evaluate fold models + ensemble on the held-out test set and OOF cross-val split.

python eval_ensemble.py --runs runs/final_r18_80x240 [runs/final_r34_80x240 ...] [--tta]

Probabilities are cached per checkpoint as test_probs[_tta].pt / val_probs[_tta].pt
so repeated evaluations are instant. Use --recompute to refresh caches.
"""
import argparse
import json
from pathlib import Path

import torch

from common import (ROOT, SPLITS, decode, device, image_path, load_checkpoint, load_image,
                    load_rows, predict_probs, predict_probs_tta)

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--tta", action="store_true")
p.add_argument("--recompute", action="store_true")
p.add_argument("--out", default=str(ROOT / "ensemble_report.json"))
args = p.parse_args()

label_map = {r["id"]: r["text"] for r in load_rows()}
splits = json.loads(SPLITS.read_text())
test_rows = [r for r in load_rows() if r["id"] in set(splits["test"])]
fold_rows = {f: [r for r in load_rows() if r["id"] in splits["folds"] and splits["folds"][r["id"]] == f]
             for f in range(splits["n_folds"])}
dev = device()
suffix = "_tta" if args.tta else ""


def probs_for(ckpt_path, rows, cache_name):
    cache = ckpt_path.parent / f"{cache_name}{suffix}.pt"
    if cache.exists() and not args.recompute:
        d = torch.load(cache, weights_only=False)
        return {sid: pr for sid, pr in zip(d["ids"], d["probs"])}
    model, cfg = load_checkpoint(ckpt_path, dev)
    imgs = [load_image(image_path(r["id"])) for r in rows]
    fn = predict_probs_tta if args.tta else predict_probs
    probs = fn(model, imgs, (cfg["h"], cfg["w"]), dev)
    torch.save({"ids": [r["id"] for r in rows], "probs": probs}, cache)
    return {sid: pr for sid, pr in zip([r["id"] for r in rows], probs)}


def summarize(name, probs):
    ids = sorted(probs)
    pred = {sid: decode(probs[sid].argmax(-1)) for sid in ids}
    wrong = [sid for sid in ids if pred[sid] != label_map[sid]]
    char = sum(a == b for sid in ids for a, b in zip(pred[sid], label_map[sid])) / (4 * len(ids))
    print(f"{name}: n={len(ids)} seq_acc={1 - len(wrong) / len(ids):.6%} "
          f"char_acc={char:.6%} errors={len(wrong)}")
    return pred, wrong


test_ens, oof_ens = {}, {}
report = {"runs": [], "tta": args.tta}
for run in args.runs:
    run = Path(run)
    for fold_dir in sorted(run.glob("fold*")):
        ckpt = fold_dir / "best.pt"
        if not ckpt.exists():
            continue
        fold = int(fold_dir.name.replace("fold", ""))
        tp = probs_for(ckpt, test_rows, "test_probs")
        vp = probs_for(ckpt, fold_rows[fold], "val_probs")
        # Single-model accuracy on test
        acc = sum(decode(pr.argmax(-1)) == label_map[sid] for sid, pr in tp.items()) / len(tp)
        print(f"  {run.name}/{fold_dir.name}: test_acc={acc:.4%}")
        report["runs"].append({"run": run.name, "fold": fold, "test_acc_if_single": acc})
        for sid, pr in tp.items():
            test_ens.setdefault(sid, []).append(pr)
        for sid, pr in vp.items():
            oof_ens.setdefault(sid, []).append(pr)

test_ens = {sid: torch.stack(v).mean(0) for sid, v in test_ens.items()}
oof_ens = {sid: torch.stack(v).mean(0) for sid, v in oof_ens.items()}
tp, tw = summarize("TEST (ensemble)", test_ens)
op, ow = summarize("OOF (ensemble)", oof_ens)

report["test"] = {"n": len(tp), "seq_acc": 1 - len(tw) / len(tp),
                  "errors": [{"id": s, "label": label_map[s], "pred": tp[s]} for s in tw]}
report["oof"] = {"n": len(op), "seq_acc": 1 - len(ow) / len(op),
                 "errors": [{"id": s, "label": label_map[s], "pred": op[s]} for s in ow]}
Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
print(f"wrote {args.out}")
