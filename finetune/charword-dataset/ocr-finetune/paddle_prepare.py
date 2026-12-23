"""Write PaddleOCR label files using the same split as the PyTorch runs.

train = folds != VAL_FOLD, val = VAL_FOLD, test = held-out test set.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
VAL_FOLD = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = ROOT / "paddle_data"
out.mkdir(exist_ok=True)

rows = [json.loads(l) for l in (DATASET / "annotations/charword.jsonl").read_text().splitlines() if l.strip()]
splits = json.loads((ROOT / "splits.json").read_text())
test = set(splits["test"])
lists = {"train": [], "val": [], "test": []}
for r in rows:
    split = "test" if r["id"] in test else ("val" if splits["folds"][r["id"]] == VAL_FOLD else "train")
    lists[split].append(f"data/{r['id']}/image.jpg\t{r['text']}")
for name, lines in lists.items():
    (out / f"{name}_list.txt").write_text("\n".join(lines) + "\n")
    print(name, len(lines))
