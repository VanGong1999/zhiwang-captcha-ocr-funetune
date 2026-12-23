"""Zero-shot PaddleOCR text recognition on the held-out test set."""
import json
import re
import sys
from pathlib import Path

from paddleocr import TextRecognition

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parent
model_name = sys.argv[1] if len(sys.argv) > 1 else "PP-OCRv5_server_rec"
labels = {json.loads(l)["id"]: json.loads(l)["text"] for l in (DATASET / "annotations/charword.jsonl").read_text().splitlines()}
test_ids = json.loads((ROOT / "splits.json").read_text())["test"]


def image_path(sid):
    return DATASET / "data" / sid / "image.jpg"

model = TextRecognition(model_name=model_name)
raw_ok = digit_ok = 0
for sid in test_ids:
    text = model.predict(str(image_path(sid)), batch_size=1)[0]["rec_text"]
    digits = re.sub(r"\D", "", text)
    raw_ok += text == labels[sid]
    digit_ok += digits == labels[sid]
n = len(test_ids)
print(f"{model_name}: n={n} raw_acc={raw_ok / n:.4%} digits_only_acc={digit_ok / n:.4%}")
