"""Report OOF + test accuracy of a CV run and collect label-error suspects for manual review.

python find_label_errors.py runs/screen_r18_64x192
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from common import ROOT, decode, image_path, load_rows

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--out", default=str(ROOT / "label_review.json"))
p.add_argument("--sheets-dir", default=str(ROOT / "review_sheets"))
p.add_argument("--conf-thresh", type=float, default=0.5,
               help="min joint probability to flag a wrong prediction as a confident disagreement")
p.add_argument("--per-sheet", type=int, default=8)
args = p.parse_args()

labels = {r["id"]: r["text"] for r in load_rows()}
run = Path(args.run)


def merge(pattern):
    merged = {}
    for f in sorted(run.glob(pattern)):
        d = torch.load(f, weights_only=False)
        for sid, pr in zip(d["ids"], d["probs"]):
            merged.setdefault(sid, []).append(pr)
    return {sid: torch.stack(v).mean(0) for sid, v in merged.items()}


def summarize(name, probs):
    ids = sorted(probs)
    pred = {sid: decode(probs[sid].argmax(-1)) for sid in ids}
    wrong = [sid for sid in ids if pred[sid] != labels[sid]]
    char = sum(a == b for sid in ids for a, b in zip(pred[sid], labels[sid])) / (4 * len(ids))
    print(f"{name}: n={len(ids)} seq_acc={1 - len(wrong) / len(ids):.4%} "
          f"char_acc={char:.4%} errors={len(wrong)}")
    return pred, wrong


oof = merge("fold*/val_probs.pt")
test = merge("fold*/test_probs.pt")
test_pred, test_wrong = summarize("TEST (fold ensemble)", test)
oof_pred, oof_wrong = summarize("OOF (cross-val)", oof)

suspects = []
for split, probs, pred, wrong in (("oof", oof, oof_pred, oof_wrong), ("test", test, test_pred, test_wrong)):
    for sid in wrong:
        pr = probs[sid]
        conf = pr.max(-1).values.prod().item()
        per_pos = []
        for pos in range(4):
            top = int(pr[pos].argmax())
            per_pos.append({"label": labels[sid][pos], "pred": str(top),
                            "p_label": round(pr[pos][int(labels[sid][pos])].item(), 4),
                            "p_pred": round(pr[pos][top].item(), 4)})
        suspects.append({
            "id": sid, "split": split, "label": labels[sid], "pred": pred[sid],
            "pred_conf": round(conf, 4), "per_pos": per_pos,
            "confident_disagreement": conf >= args.conf_thresh,
        })
if test:
    for f in sorted(run.glob("fold*/test_probs.pt")):
        d = torch.load(f, weights_only=False)
        acc = sum(decode(pr.argmax(-1)) == labels[sid] for sid, pr in zip(d["ids"], d["probs"])) / len(d["ids"])
        print(f"  {f.parent.name}: test_acc={acc:.4%}")

suspects.sort(key=lambda s: -s["pred_conf"])
Path(args.out).write_text(json.dumps(suspects, indent=1, ensure_ascii=False))
print(f"wrote {len(suspects)} disagreements -> {args.out}")
for s in suspects[:40]:
    print(f"  {s['split']:4s} conf={s['pred_conf']:.3f} label={s['label']} pred={s['pred']} {s['id']}")

# Contact sheets for manual visual review.
sheets_dir = Path(args.sheets_dir)
sheets_dir.mkdir(parents=True, exist_ok=True)
for old in sheets_dir.glob("sheet_*.png"):
    old.unlink()
scale, cell_w, cell_h, cols = 3, 380, 170, 2
rows_per_sheet = max(1, args.per_sheet // cols)
for si in range(0, len(suspects), args.per_sheet):
    chunk = suspects[si:si + args.per_sheet]
    nrows = (len(chunk) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, nrows * cell_h), "white")
    draw = ImageDraw.Draw(canvas)
    for j, s in enumerate(chunk):
        im = Image.open(image_path(s["id"])).convert("RGB").resize((120 * scale, 40 * scale), Image.LANCZOS)
        x, y = (j % cols) * cell_w + 10, (j // cols) * cell_h + 24
        canvas.paste(im, (x, y))
        draw.text((x, y - 20), f"#{si + j} label={s['label']} pred={s['pred']} conf={s['pred_conf']:.2f}", fill="black")
    out = sheets_dir / f"sheet_{si // args.per_sheet:02d}.png"
    canvas.save(out)
    print("sheet", out, f"#{si}..#{si + len(chunk) - 1}")
