"""Collect training/eval metrics into reports/metrics_summary.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
out = {"runs": {}, "e2e": {}}
for run_dir in sorted((ROOT / "runs").iterdir()):
    if not run_dir.is_dir():
        continue
    lj = run_dir / "log.json"
    if lj.exists():
        d = json.loads(lj.read_text())
        log = d.get("log", [])
        best = max(log, key=lambda x: x.get("val_acc", x.get("sample_all4_iou50", 0))) if log else None
        out["runs"][run_dir.name] = {"summary": d.get("summary"), "best_epoch": best,
                                      "epochs": len(log)}
for f in sorted((ROOT / "reports").glob("e2e_*.json")):
    d = json.loads(f.read_text())
    out["e2e"][f.name] = d.get("summary")
(ROOT / "reports" / "metrics_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print(json.dumps(out, ensure_ascii=False, indent=1))
