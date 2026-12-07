"""Ekspor ONNX model 12 kelas (c12) untuk Jetson AGX Xavier (JetPack 5.1.3, TensorRT 8.5.2).

Jalankan dari ROOT proyek, dengan venv skr_tal_v2 aktif:
    python src/export/export_onnx_c12.py

Keluaran di exports/onnx_c12/ :
    stage1_c12_s0_b1.onnx / _b16.onnx         Stage 1 YOLO11n-seg single-cls, imgsz 640
    single_c12_s0_b1.onnx / _b16.onnx         Single-stage MTL baseline, imgsz 640
    single_c12_B1_s0_b1.onnx                  Single-stage B1 (arsitektur sama dengan baseline,
                                              hanya untuk bukti latensi identik)
    stage2_c12_s0.onnx (+ _meta.json)         Stage 2 MobileNetV3-Small 12 kelas, batch dinamis 1-128

Semua dari seed 0, fold 0. Latensi tidak bergantung pada fold.
Opset 17: batas atas parser ONNX TensorRT 8.5.
"""
import json
import shutil
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exports" / "onnx_c12"
OUT.mkdir(parents=True, exist_ok=True)
OPSET = 17
IMGSZ = 640

S1 = ROOT / "runs/stage1/baseline_640_s0_c12/fold_0/weights/best.pt"
SS = ROOT / "runs/single_stage/mtl_head_wloss_640_s0_c12/fold_0/weights/best.pt"
B1 = ROOT / "runs/single_stage/mtl_head_wloss_640_s0_c12_B1_noscale/fold_0/weights/best.pt"
S2 = ROOT / "runs/stage2/gtjitter_w96_s224_ls01_s0_c12/fold_0/best.pt"
S2_CFG = ROOT / "configs/stage2_c12.yaml"


def yolo(best, name, batch):
    from ultralytics import YOLO
    model = YOLO(str(best))
    print(f"[info] {name}: {len(model.names)} nama kelas di checkpoint")
    p = model.export(format="onnx", imgsz=IMGSZ, batch=batch, opset=OPSET,
                     simplify=True, dynamic=False, half=False, device="cpu")
    dst = OUT / name
    shutil.move(str(p), str(dst))
    return dst


def stage2():
    import torch.nn as nn
    import torchvision
    cfg = yaml.safe_load(open(S2_CFG))
    size = cfg["input_size"]
    ck = torch.load(S2, map_location="cpu", weights_only=False)
    nc = len(ck["classes"])
    assert nc == 12, f"Stage 2 punya {nc} kelas, bukan 12"
    m = torchvision.models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, nc)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    dst = OUT / "stage2_c12_s0.onnx"
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
              opset_version=OPSET)
    dummy = torch.zeros(1, 3, size, size)
    try:
        torch.onnx.export(m, (dummy,), str(dst), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(m, (dummy,), str(dst), **kw)
    json.dump({"classes": ck["classes"], "input_size": size, "window": cfg["window"]},
              open(OUT / "stage2_c12_s0_meta.json", "w"), indent=2)
    return dst


def check(path):
    import onnx
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    def shp(v):
        return [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
    ins = {i.name: shp(i) for i in m.graph.input}
    outs = {o.name: shp(o) for o in m.graph.output}
    opset = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))
    return f"opset {opset} | in {ins} | out {outs}"


if __name__ == "__main__":
    import ultralytics
    print(f"torch {torch.__version__} | ultralytics {ultralytics.__version__}")
    jobs = [
        lambda: yolo(S1, "stage1_c12_s0_b1.onnx", 1),
        lambda: yolo(S1, "stage1_c12_s0_b16.onnx", 16),
        lambda: yolo(SS, "single_c12_s0_b1.onnx", 1),
        lambda: yolo(SS, "single_c12_s0_b16.onnx", 16),
        lambda: yolo(B1, "single_c12_B1_s0_b1.onnx", 1),
        stage2,
    ]
    ok = 0
    for fn in jobs:
        try:
            d = fn()
            print(f"OK   {d.name}  {d.stat().st_size/1e6:.2f} MB  {check(d)}")
            ok += 1
        except Exception as e:
            print(f"GAGAL: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(jobs)} berhasil. Folder: {OUT}")
