"""Summarize ensemble metrics from cached probability files (no model inference)."""
import json
from pathlib import Path

import numpy as np
import torch

from common import ROOT, SPLITS, decode, load_rows

labels = {r["id"]: r["text"] for r in load_rows()}
splits = json.loads(SPLITS.read_text())
test_ids = set(splits["test"])
RUNS = {"final_r18_80x240": range(5), "screen_r18_64x192": range(5)}


def load_cache(path):
    d = torch.load(path, weights_only=False)
    return {sid: pr for sid, pr in zip(d["ids"], d["probs"])}


def gather(tta=False):
    suf = "_tta" if tta else ""
    test_models, oof_models = {}, {}
    for run, folds in RUNS.items():
        for f in folds:
            fd = ROOT / "runs" / run / f"fold{f}"
            test_models[f"{run}/fold{f}"] = load_cache(fd / f"test_probs{suf}.pt")
            oof_models[f"{run}/fold{f}"] = load_cache(fd / f"val_probs{suf}.pt")
    return test_models, oof_models


def ensemble(model_probs, ids):
    return {sid: torch.stack([m[sid] for m in model_probs.values() if sid in m]).mean(0) for sid in ids}


def conf_stats(probs):
    joint, minchar = [], []
    for pr in probs.values():
        mx = pr.max(-1).values
        joint.append(float(mx.prod()))
        minchar.append(float(mx.min()))
    j, m = np.array(joint), np.array(minchar)
    return {"joint_mean": round(float(j.mean()), 4), "joint_p5": round(float(np.percentile(j, 5)), 4),
            "joint_min": round(float(j.min()), 4), "minchar_mean": round(float(m.mean()), 4),
            "frac_joint_lt_0.5": round(float((j < 0.5).mean()), 4)}


def acc(probs, ids=None):
    ids = sorted(probs) if ids is None else ids
    wrong = [s for s in ids if decode(probs[s].argmax(-1)) != labels[s]]
    char = sum(a == b for s in ids for a, b in zip(decode(probs[s].argmax(-1)), labels[s])) / (4 * len(ids))
    return {"n": len(ids), "seq_acc": round(1 - len(wrong) / len(ids), 6), "char_acc": round(char, 6),
            "errors": len(wrong), "wrong_ids": wrong}


out = {}
for tag, tta in (("noTTA", False), ("TTA", True)):
    try:
        test_models, oof_models = gather(tta)
    except FileNotFoundError as e:
        print(f"skip {tag}: {e}")
        continue
    ids = sorted(test_ids)
    ens = ensemble(test_models, ids)
    oof_ids = sorted(splits["folds"])
    oof_ens = ensemble(oof_models, oof_ids)
    single_accs = [acc(m)["seq_acc"] for m in test_models.values()]
    # disagreement among models vs ensemble
    disagree = [s for s in ids if len({decode(m[s].argmax(-1)) for m in test_models.values()}) > 1]
    per_run = {}
    for run in RUNS:
        ms = {k: v for k, v in test_models.items() if k.startswith(run)}
        per_run[run] = {"single_accs": [acc(m)["seq_acc"] for m in ms.values()],
                        "ensemble": acc(ensemble(ms, ids)), "conf": conf_stats(ensemble(ms, ids))}
    out[tag] = {
        "test": {**acc(ens), "conf": conf_stats(ens),
                 "single_accs": single_accs, "single_mean_acc": round(float(np.mean(single_accs)), 6),
                 "single_min_acc": round(float(np.min(single_accs)), 6),
                 "samples_with_model_disagreement": len(disagree), "disagree_ids": disagree},
        "oof": {**acc(oof_ens), "conf": conf_stats(oof_ens)},
        "by_run": per_run,
    }
    print(f"=== {tag} ===")
    print("TEST ensemble:", {k: v for k, v in out[tag]["test"].items() if k not in ("disagree_ids",)})
    print("OOF  ensemble:", out[tag]["oof"])
    for run, d in per_run.items():
        print(f"  {run}: singles={d['single_accs']} ens={d['ensemble']['seq_acc']} conf={d['conf']}")

# Hard-sample deep dive (no-TTA + TTA caches)
hard = ["charword/2026-12-20/051325_49e3049a", "charword/2026-12-20/025434_50707b04"]
hard_out = {}
for tag, tta in (("noTTA", False), ("TTA", True)):
    test_models, _ = gather(tta)
    for sid in hard:
        per = {k: decode(m[sid].argmax(-1)) for k, m in test_models.items()}
        avg = torch.stack([m[sid] for m in test_models.values()]).mean(0)
        top2 = []
        for p in range(4):
            vals, idxs = torch.topk(avg[p], 2)
            top2.append([(str(int(j)), round(float(v), 4)) for v, j in zip(vals, idxs)])
        hard_out.setdefault(sid, {"label": labels[sid]})[tag] = {
            "per_model": per,
            "votes": {v: list(per.values()).count(v) for v in sorted(set(per.values()))},
            "ensemble": decode(avg.argmax(-1)),
            "ensemble_top2_per_pos": top2,
        }
for sid, d in hard_out.items():
    print("HARD", sid.split("/")[-1], json.dumps(d, ensure_ascii=False))
out["hard_samples"] = hard_out

(ROOT / "reports" / "metrics_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("wrote reports/metrics_summary.json")
