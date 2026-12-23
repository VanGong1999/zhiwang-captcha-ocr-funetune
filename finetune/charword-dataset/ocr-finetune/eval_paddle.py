"""Zero-shot PaddleOCR baseline on the held-out test set (CPU, .venv-paddle).

.venv-paddle/bin/python eval_paddle.py
"""
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
ANNOTATIONS = DATASET / "annotations" / "charword.jsonl"
RELABELS = ROOT / "relabels.json"


def image_path(sample_id):
    return DATASET / "data" / sample_id / "image.jpg"


rows = [json.loads(line) for line in ANNOTATIONS.read_text().splitlines() if line.strip()]
if RELABELS.exists():
    relabel = json.loads(RELABELS.read_text())
    for r in rows:
        if r["id"] in relabel:
            r["text"] = relabel[r["id"]]
splits = json.loads((ROOT / "splits.json").read_text())
test_ids = set(splits["test"])
rows = [r for r in rows if r["id"] in test_ids]

os.environ.setdefault("OMP_NUM_THREADS", "4")
from paddleocr import PaddleOCR  # noqa: E402

t0 = time.time()
ocr = PaddleOCR(lang="en", use_doc_orientation_classify=False, use_doc_unwarping=False,
                use_textline_orientation=False)
init_sec = time.time() - t0
paths = [str(image_path(r["id"])) for r in rows]
t1 = time.time()
res = ocr.predict(paths)
infer_sec = time.time() - t1

out = []
for r, o in zip(rows, res):
    txt = "".join(o.get("rec_texts", []))
    out.append({"id": r["id"], "label": r["text"], "pred": txt,
                "rec_scores": [float(s) for s in o.get("rec_scores", [])]})

seq_ok = sum(o["pred"] == o["label"] for o in out)
char_ok = sum(a == b for o in out for a, b in zip(o["pred"].ljust(4)[:4], o["label"]))
summary = {
    "n": len(out), "seq_acc": seq_ok / len(out), "char_acc": char_ok / (4 * len(out)),
    "init_sec": round(init_sec, 1), "infer_sec": round(infer_sec, 1),
    "sec_per_image": round(infer_sec / len(out), 3),
    "wrong": [o for o in out if o["pred"] != o["label"]],
}
(ROOT / "reports" / "paddle_zero_shot.json").write_text(
    json.dumps({"summary": summary, "rows": out}, indent=1, ensure_ascii=False))
print(json.dumps({k: v for k, v in summary.items() if k != "wrong"}, ensure_ascii=False))
print("wrong count:", len(summary["wrong"]))
