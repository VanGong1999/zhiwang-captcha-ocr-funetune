"""Export clickword classifier + CenterNet detector to ONNX and build self-contained assets.

Outputs under models/onnx + models/assets:
  models/onnx/cls_00_cls3_r18_64.onnx   input images (N,3,64,64) -> probs (N,487)
  models/onnx/det_best.onnx             input images (1,3,128,256) -> hm (1,1,32,64), wh (1,2,32,64), off (1,2,32,64)
  models/assets/vocab.json, bg6.png,bg8.png,bg9.png, template_matrix.npy, manifest.json
"""
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import timm

from data_cls import ROOT, DATASET, load_vocab
from det_model import GlyphDetector, IN_W, IN_H
from synth import load_sprite_bank
from PIL import Image

MODELS = ROOT / "models"
ONNX_DIR = MODELS / "onnx"
ASSETS = MODELS / "assets"


class ClsOnnx(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x).softmax(-1)


def export_classifier(ckpt_path, out_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    m = timm.create_model(cfg["arch"], pretrained=False, num_classes=cfg["num_classes"], drop_rate=cfg.get("drop", 0.2))
    m.load_state_dict(ckpt["state_dict"]); m.eval()
    wrapper = ClsOnnx(m).eval()
    dummy = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        ref = wrapper(dummy).numpy()
    torch.onnx.export(wrapper, (dummy,), str(out_path), input_names=["images"], output_names=["probs"],
                      dynamic_axes={"images": {0: "batch"}, "probs": {0: "batch"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"images": dummy.numpy()})[0]
    print(f"classifier onnx {out_path.name} size={out_path.stat().st_size/1e6:.1f}MB diff={np.abs(got-ref).max():.2e}")
    return {"file": f"onnx/{out_path.name}", "input": "images N,3,64,64", "output": "probs N,487",
            "max_abs_diff": float(np.abs(got - ref).max())}


def export_detector(ckpt_path, out_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = GlyphDetector(ckpt["cfg"]["backbone"], pretrained=False)
    m.load_state_dict(ckpt["state_dict"]); m.eval()
    dummy = torch.randn(1, 3, IN_H, IN_W)
    with torch.no_grad():
        ref = [t.numpy() for t in m(dummy)]
    torch.onnx.export(m, (dummy,), str(out_path), input_names=["images"], output_names=["hm", "wh", "off"],
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"images": dummy.numpy()})
    diffs = [float(np.abs(g - r).max()) for g, r in zip(got, ref)]
    print(f"detector onnx {out_path.name} size={out_path.stat().st_size/1e6:.1f}MB diffs={diffs}")
    return {"file": f"onnx/{out_path.name}", "input": f"images 1,3,{IN_H},{IN_W}", "output": "hm 1,1,32,64; wh 1,2,32,64; off 1,2,32,64",
            "max_abs_diff": max(diffs)}


def build_assets():
    ASSETS.mkdir(parents=True, exist_ok=True)
    vocab, _ = load_vocab()
    (ASSETS / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    for name in ["bg6", "bg8", "bg9"]:
        shutil.copy2(DATASET / "backgrounds" / f"{name}.png", ASSETS / f"{name}.png")
    bank = load_sprite_bank()
    rows, n_ang = [], 90
    for c in vocab:
        for a in range(-45, 45):
            sp = bank.get((c, a))
            if sp is None:
                rows.append(np.zeros(784, np.float32))
                continue
            alpha = sp[0]
            im = Image.fromarray((alpha > 15).astype(np.uint8) * 255).resize((28, 28), Image.BILINEAR)
            rows.append((np.asarray(im, dtype=np.float32) / 255.0).reshape(-1))
    T = np.stack(rows).astype(np.float32)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-6
    np.save(ASSETS / "template_matrix.npy", T.astype(np.float32))
    print("template matrix", T.shape, (T.nbytes / 1e6), "MB")
    return {"vocab": "assets/vocab.json", "backgrounds": ["assets/bg6.png", "assets/bg8.png", "assets/bg9.png"],
            "template_matrix": "assets/template_matrix.npy", "template_grid": 28, "angles": 90,
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "stride": 4,
            "scale_orig_to_input": 256.0 / 310.0}


def main():
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"classifier": export_classifier(MODELS / "cls_00_cls3_r18_64.pt", ONNX_DIR / "cls_00_cls3_r18_64.onnx"),
                "detector": export_detector(MODELS / "det_best.pt", ONNX_DIR / "det_best.onnx"),
                "assets": build_assets()}
    (MODELS / "onnx" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print("wrote", MODELS / "onnx" / "manifest.json")


if __name__ == "__main__":
    main()
