"""Ekspor ONNX opset 12 MobileNetV4-Conv-Small (timm) 13 kelas untuk uji Jetson. Jalankan dari ROOT proyek.

    python src/export/export_onnx_stage2_mnv4.py                      # bobot ImageNet + head baru (untuk uji latensi/TRT)
    python src/export/export_onnx_stage2_mnv4.py --ckpt runs/stage2/<run>/fold_0/best.pt   # bobot hasil training

Tanpa --ckpt: backbone berbobot ImageNet dan head Linear 13 kelas diinisialisasi acak (BUKAN model terlatih; hanya
untuk mengukur kompatibilitas ONNX/TensorRT dan latensi). Pola ekspor sama dengan stage2() di export_onnx_opset12.py:
input `input` batch x3x224x224, output `logits`, batch dinamis, opset 12. Mengekspor di CPU.
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exports" / "onnx"
OPSET = 12
BACKBONE = "mobilenetv4_conv_small.e2400_r224_in1k"
SIZE = 224
CLASSES = ["Burr", "Eliptocyte", "Hypochromia", "Macrocyte", "Microcyte", "Normal", "Ovalocyte",
           "Schistocyte", "Spherocyte", "Stomatocyte", "Target", "Teardrop", "Uncategorized"]


def main():
    import timm

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    m = timm.create_model(BACKBONE, pretrained=a.ckpt is None, num_classes=len(CLASSES), drop_rate=0.2)
    classes = CLASSES
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["state_dict"])
        classes = ck["classes"]
    m = m.eval().cpu()
    print("parameter:", sum(p.numel() for p in m.parameters()))
    name = a.name or ("stage2_mnv4_224_s0.onnx" if a.ckpt else "stage2_mnv4_224_imagenet_headrandom.onnx")
    dst = OUT / name
    x = torch.rand(1, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=OPSET)
    try:
        torch.onnx.export(m, (x,), str(dst), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(m, (x,), str(dst), **kw)
    (OUT / (dst.stem + "_meta.json")).write_text(json.dumps({"classes": classes, "input_size": SIZE, "window": 96,
                                                             "backbone": BACKBONE}, indent=2))
    print(f"OK {dst} {dst.stat().st_size / 1e6:.2f} MB")

    mod = onnx.load(str(dst))
    print("opset", [o.version for o in mod.opset_import])
    ops = collections.Counter(n.op_type for n in mod.graph.node)
    print("ops", len(ops), sorted(ops))

    s = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"])
    for b in (1, 5):  # batch dinamis: periksa dua ukuran
        xb = torch.rand(b, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(b))
        with torch.no_grad():
            ref = m(xb).numpy()
        out = s.run(None, {"input": xb.numpy()})[0]
        print(f"batch {b}: logits {out.shape} maxabs {np.abs(out - ref).max():.3e} (ref maks {np.abs(ref).max():.2f})")


if __name__ == "__main__":
    main()
