"""Export trained checkpoints to ONNX (outputs per-position softmax probabilities).

The model's AdaptiveAvgPool2d((1, 8)) is rewritten as explicit bin means so the legacy
TorchScript ONNX exporter can handle it (output size 1/8 does not divide the feature map).

Single model:
  python export_onnx.py --model runs/final_r18_80x240/fold0/best.pt --out models/r18_80_fold0.onnx
Whole deployment manifest:
  python export_onnx.py --manifest models/manifest.json --out-dir models/onnx
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from common import load_checkpoint


class OnnxDigitNet(torch.nn.Module):
    """Equivalent to DigitNet at fixed input size, built from ONNX-friendly ops."""

    def __init__(self, m, in_w, out_w):
        super().__init__()
        self.backbone = m.backbone
        self.drop = m.drop
        self.head = m.head
        self.bins = []
        for i in range(out_w):
            lo = math.floor(i * in_w / out_w)
            hi = math.ceil((i + 1) * in_w / out_w)
            self.bins.append((lo, hi))

    def forward(self, x):
        f = self.backbone.forward_features(x)
        pooled = torch.stack([f[:, :, :, lo:hi].mean(dim=(2, 3)) for lo, hi in self.bins], dim=-1)
        logits = self.head(self.drop(pooled.flatten(1))).view(-1, 4, 10)
        return logits.softmax(-1)


def export_one(model_path, out_path, opset=17, verbose=True):
    dev = torch.device("cpu")
    model, cfg = load_checkpoint(model_path, dev)
    h, w = cfg["h"], cfg["w"]
    P = model.pool.output_size[1]
    with torch.no_grad():
        feat = model.backbone.forward_features(torch.zeros(1, 3, h, w, device=dev))
        feat_w = feat.shape[-1]
    wrapper = OnnxDigitNet(model, feat_w, P).eval()
    dummy = torch.randn(2, 3, h, w)
    with torch.no_grad():
        ref = model(dummy).softmax(-1)
        got = wrapper(dummy)
    wrap_diff = float((ref - got).abs().max())
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper, (dummy,), str(out), input_names=["images"], output_names=["probs"],
        dynamic_axes={"images": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=opset, dynamo=False,
    )
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    y_onnx = sess.run(None, {"images": dummy.numpy()})[0]
    diff = float(np.abs(y_onnx - ref.numpy()).max())
    if verbose:
        print(f"exported {out.name} ({out.stat().st_size / 1e6:.1f} MB) input=1x3x{h}x{w} "
              f"wrapper_diff={wrap_diff:.1e} onnx_diff={diff:.1e}")
    return {"file": out.name, "h": h, "w": w, "opset": opset, "onnx_vs_torch_max_abs_diff": diff}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--out")
    p.add_argument("--manifest")
    p.add_argument("--out-dir")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text())
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        exported = []
        for e in manifest:
            res = export_one(Path(args.manifest).parent / e["file"], out_dir / (Path(e["file"]).stem + ".onnx"),
                             opset=args.opset, verbose=True)
            res["role"] = e["role"]
            exported.append(res)
        (out_dir / "manifest.json").write_text(json.dumps(exported, indent=1))
        print(f"exported {len(exported)} models -> {out_dir}")
    else:
        if not (args.model and args.out):
            p.error("provide --model/--out or --manifest/--out-dir")
        export_one(args.model, args.out, opset=args.opset)
