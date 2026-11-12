"""Ekspor ONNX opset 12 (TensorRT 8.2 / JetPack 4.6) ke exports/onnx/. Jalankan dari ROOT proyek."""
import json
import shutil
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exports" / "onnx"
OUT.mkdir(parents=True, exist_ok=True)
OPSET = 12
IMGSZ = 640

S1 = ROOT / "runs/stage1/baseline_640_s0/fold_0/weights/best.pt"
S2 = ROOT / "runs/stage2/gtjitter_w96_s224_ls01_s0/fold_0/best.pt"
S2_CFG = ROOT / "configs/stage2_inp224_ls01.yaml"
SS = ROOT / "runs/single_stage/mtl_head_wloss_640_s0/fold_0/weights/best.pt"


def yolo(best, name):
    from ultralytics import YOLO
    p = YOLO(str(best)).export(format="onnx", imgsz=IMGSZ, batch=1, opset=OPSET,
                               simplify=True, dynamic=False, half=False)
    dst = OUT / name
    shutil.move(str(p), str(dst))
    return dst


def stage2():
    import torch.nn as nn
    import torchvision
    cfg = yaml.safe_load(open(S2_CFG))
    size = cfg["input_size"]
    ck = torch.load(S2, map_location="cpu", weights_only=False)
    m = torchvision.models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(ck["classes"]))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    dst = OUT / "stage2_v3_224_s0.onnx"
    kw = dict(input_names=["input"], output_names=["logits"],
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=OPSET)
    try:
        torch.onnx.export(m, (torch.zeros(1, 3, size, size),), str(dst), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(m, (torch.zeros(1, 3, size, size),), str(dst), **kw)
    json.dump({"classes": ck["classes"], "input_size": size, "window": cfg["window"]},
              open(OUT / "stage2_v3_224_s0_meta.json", "w"), indent=2)
    return dst


if __name__ == "__main__":
    for fn in (lambda: yolo(S1, "stage1_yolo11n_s0.onnx"), stage2,
               lambda: yolo(SS, "single_stage_baseline_s0.onnx")):
        try:
            d = fn()
            print(f"OK {d} {d.stat().st_size/1e6:.2f} MB")
        except Exception as e:
            print(f"GAGAL: {e}")
