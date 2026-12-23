"""Copy selected checkpoints into models/ and write manifest.json."""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent

p = argparse.ArgumentParser()
p.add_argument("--cls", nargs="*", default=[], help="classifier checkpoint paths")
p.add_argument("--det", default=None, help="detector checkpoint path")
p.add_argument("--out", default=str(ROOT / "models"))
args = p.parse_args()

out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
manifest = {"classifiers": [], "detector": None, "vocab": json.loads((ROOT / "vocab.json").read_text())["chars"]}

for i, cp in enumerate(args.cls):
    src = Path(cp)
    dst = out / f"cls_{i:02d}_{src.parent.name}.pt"
    shutil.copy2(src, dst)
    log = src.parent / "log.json"
    summary = json.loads(log.read_text()).get("summary") if log.exists() else None
    manifest["classifiers"].append({"path": str(dst.name), "source": str(src), "summary": summary})
    print("copied", dst)

if args.det:
    src = Path(args.det)
    dst = out / "det_best.pt"
    shutil.copy2(src, dst)
    log = src.parent / "log.json"
    summary = json.loads(log.read_text()).get("summary") if log.exists() else None
    manifest["detector"] = {"path": dst.name, "source": str(src), "summary": summary}
    print("copied", dst)

(out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
print("wrote", out / "manifest.json")
