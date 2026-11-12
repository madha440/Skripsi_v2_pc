"""Ekspor model final ke ONNX untuk konversi TensorRT di Jetson Orin Nano.

Letakkan di  src/export/export_onnx.py  dan jalankan dari ROOT proyek:

    python src/export/export_onnx.py

Keluaran di artifacts/:
    stage1_s0.onnx            Stage 1 YOLO11n-seg single-cls, batch 1, imgsz 640
    stage2_s0.onnx            Stage 2 MobileNetV3-Small 13 kelas, batch dinamis 1-128
    single_stage_s0.onnx      Single-stage MTL YOLO11n-seg 13 kelas, batch 1, imgsz 640

Catatan konversi TensorRT di Jetson (jalankan di Jetson setelah file ONNX disalin):
    # FP16 (disarankan untuk semua model):
    trtexec --onnx=stage1_s0.onnx --saveEngine=stage1_s0_fp16.engine --fp16 --workspace=2048
    trtexec --onnx=stage2_s0.onnx --saveEngine=stage2_s0_fp16.engine --fp16 \
            --minShapes=input:1x3x224x224 --optShapes=input:32x3x224x224 --maxShapes=input:128x3x224x224
    trtexec --onnx=single_stage_s0.onnx --saveEngine=single_stage_s0_fp16.engine --fp16 --workspace=2048

    # INT8 (butuh data kalibrasi; coba setelah FP16 berhasil):
    trtexec --onnx=stage1_s0.onnx --saveEngine=stage1_s0_int8.engine --int8 \
            --calib=artifacts/calib_stage1.bin --workspace=2048
    trtexec --onnx=single_stage_s0.onnx --saveEngine=single_stage_s0_int8.engine --int8 \
            --calib=artifacts/calib_single.bin --workspace=2048
"""
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts"
OUT.mkdir(exist_ok=True)

SEED = 0
STAGE1_RUN = ROOT / "runs/stage1/baseline_640_s0"
STAGE2_RUN = ROOT / f"runs/stage2/gtjitter_w96_s224_ls01_s{SEED}"
SINGLE_RUN = ROOT / f"runs/single_stage/mtl_head_wloss_640_s{SEED}"
STAGE2_CFG = ROOT / "configs/stage2_inp224_ls01.yaml"
IMGSZ = 640
DEVICE = torch.device("cpu")  # ekspor ONNX di CPU agar portabel


def log(msg):
    print(f"[export] {msg}")


# --------------------------------------------------------------------------
# Stage 1
# --------------------------------------------------------------------------
def export_stage1():
    from ultralytics import YOLO

    best = STAGE1_RUN / "fold_0/weights/best.pt"
    if not best.exists():
        sys.exit(f"Tidak ada {best}. Pastikan Stage 1 sudah dilatih.")
    out = OUT / "stage1_s0.onnx"
    log(f"Stage 1: {best.name} -> {out.name}")
    model = YOLO(str(best))
    model.export(format="onnx", imgsz=IMGSZ, batch=1, opset=17,
                 simplify=True, dynamic=False, half=False)
    exported = best.parent / (best.stem + ".onnx")
    if exported.exists():
        exported.rename(out)
    elif (best.parent.parent.parent / "stage1_s0.onnx").exists():
        (best.parent.parent.parent / "stage1_s0.onnx").rename(out)
    log(f"  -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


# --------------------------------------------------------------------------
# Stage 2
# --------------------------------------------------------------------------
def export_stage2():
    import torch.nn as nn
    import torchvision

    best = STAGE2_RUN / "fold_0/best.pt"
    if not best.exists():
        sys.exit(f"Tidak ada {best}. Pastikan Stage 2 sudah dilatih.")
    cfg = yaml.safe_load(open(STAGE2_CFG))
    S = cfg["input_size"]

    ck = torch.load(best, map_location=DEVICE, weights_only=False)
    nc = len(ck["classes"])
    m = torchvision.models.mobilenet_v3_small(weights=None)
    last = m.classifier[3]
    assert isinstance(last, nn.Linear)
    m.classifier[3] = nn.Linear(last.in_features, nc)
    m.load_state_dict(ck["state_dict"])
    m.eval()

    out = OUT / "stage2_s0.onnx"
    log(f"Stage 2: {best.name} -> {out.name} (input {S}x{S}, batch dinamis 1-128)")
    dummy = torch.zeros(1, 3, S, S)
    torch.onnx.export(
        m, (dummy,), str(out),
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    json.dump({"classes": ck["classes"], "input_size": S, "window": cfg["window"]},
              open(OUT / "stage2_s0_meta.json", "w"), indent=2)
    log(f"  -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    log(f"  -> {OUT / 'stage2_s0_meta.json'} (daftar kelas dan parameter crop)")
    return out


# --------------------------------------------------------------------------
# Single-stage
# --------------------------------------------------------------------------
def export_single_stage():
    from ultralytics import YOLO

    best = SINGLE_RUN / "fold_0/weights/best.pt"
    if not best.exists():
        sys.exit(f"Tidak ada {best}. Pastikan single-stage sudah dilatih.")
    out = OUT / "single_stage_s0.onnx"
    log(f"Single-stage: {best.name} -> {out.name}")
    model = YOLO(str(best))
    model.export(format="onnx", imgsz=IMGSZ, batch=1, opset=17,
                 simplify=True, dynamic=False, half=False)
    exported = best.parent / (best.stem + ".onnx")
    if exported.exists():
        exported.rename(out)
    log(f"  -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


# --------------------------------------------------------------------------
# Ringkasan
# --------------------------------------------------------------------------
def main():
    import ultralytics
    log(f"torch {torch.__version__} | ultralytics {ultralytics.__version__} | device {DEVICE}")
    results = {}
    for name, fn in [("stage1", export_stage1), ("stage2", export_stage2), ("single_stage", export_single_stage)]:
        try:
            p = fn()
            results[name] = {"status": "ok", "path": str(p), "size_MB": round(p.stat().st_size / 1e6, 1)}
        except Exception as e:
            results[name] = {"status": "error", "error": str(e)}
            log(f"  ERROR pada {name}: {e}")
    print()
    print("=== RINGKASAN EKSPOR ===")
    for k, v in results.items():
        if v["status"] == "ok":
            print(f"  {k:<16} OK  {v['path']}  ({v['size_MB']} MB)")
        else:
            print(f"  {k:<16} GAGAL  {v['error']}")
    json.dump(results, open(OUT / "export_results.json", "w"), indent=2)
    print(f"\nFile ONNX tersimpan di: {OUT}")
    print("Salin seluruh folder artifacts/ ke Jetson lalu jalankan perintah trtexec di komentar atas skrip ini.")


if __name__ == "__main__":
    main()
