"""Ensemble evaluation on the held-out test set + out-of-fold label-noise report.

python evaluate.py runs/r18_80x240 [runs/other ...]
"""
import argparse
import json
from pathlib import Path

import torch

from common import ROOT, decode, load_rows

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+")
p.add_argument("--suspect-out", default=str(ROOT / "suspects.json"))
args = p.parse_args()

labels = {r["id"]: r["text"] for r in load_rows()}


def collect(name):
    merged = {}
    for run in args.runs:
        for f in sorted(Path(run).glob(f"fold*/{name}")) + sorted(Path(run).glob(f"full/{name}")):
            d = torch.load(f, weights_only=False)
            for sid, pr in zip(d["ids"], d["probs"]):
                merged.setdefault(sid, []).append(pr)
    return {sid: torch.stack(v).mean(0) for sid, v in merged.items()}


def report(title, probs):
    ids = sorted(probs)
    pred = {sid: decode(probs[sid].argmax(-1)) for sid in ids}
    wrong = [sid for sid in ids if pred[sid] != labels[sid]]
    char = sum(a == b for sid in ids for a, b in zip(pred[sid], labels[sid])) / (4 * len(ids))
    print(f"{title}: n={len(ids)} seq_acc={1 - len(wrong) / len(ids):.4%} char_acc={char:.4%} errors={len(wrong)}")
    return pred, wrong


test_probs = collect("test_probs.pt")
test_pred, test_wrong = report("TEST (ensemble)", test_probs)

for run in args.runs:
    for f in sorted(Path(run).glob("*/test_probs.pt")):
        d = torch.load(f, weights_only=False)
        acc = sum(decode(pr.argmax(-1)) == labels[sid] for sid, pr in zip(d["ids"], d["probs"])) / len(d["ids"])
        print(f"  {f.parent}: test_acc={acc:.4%}")

oof_probs = collect("val_probs.pt")
suspects = []
if oof_probs:
    oof_pred, oof_wrong = report("OOF (cross-val)", oof_probs)
    for split, probs, wrong in (("oof", oof_probs, oof_wrong), ("test", test_probs, test_wrong)):
        for sid in wrong:
            pr = probs[sid]
            conf = pr.max(-1).values.prod().item()
            suspects.append({"id": sid, "split": split, "label": labels[sid], "pred": decode(pr.argmax(-1)),
                             "pred_conf": round(conf, 4)})
    suspects.sort(key=lambda s: -s["pred_conf"])
    Path(args.suspect_out).write_text(json.dumps(suspects, indent=1, ensure_ascii=False))
    print(f"wrote {len(suspects)} disagreements -> {args.suspect_out}")
    for s in suspects[:40]:
        print(f"  {s['split']:4s} conf={s['pred_conf']:.3f} label={s['label']} pred={s['pred']} {s['id']}")
