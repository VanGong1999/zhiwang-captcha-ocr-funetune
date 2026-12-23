"""Hold out a fixed test set and assign the rest to K cross-validation folds."""
import argparse
import json
import random

from common import SPLITS, load_rows

parser = argparse.ArgumentParser()
parser.add_argument("--test-frac", type=float, default=0.15)
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

ids = sorted(r["id"] for r in load_rows())
random.Random(args.seed).shuffle(ids)
n_test = round(len(ids) * args.test_frac)
test, rest = ids[:n_test], ids[n_test:]
folds = {sid: i % args.folds for i, sid in enumerate(rest)}
SPLITS.write_text(json.dumps({"seed": args.seed, "n_folds": args.folds, "test": sorted(test), "folds": folds}, indent=1))
print(f"test={len(test)} trainval={len(rest)} folds={args.folds}")
