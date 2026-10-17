"""Training Stage 1 (deteksi + segmentasi satu kelas "sel") dengan 5-fold CV.

Letakkan di  src/stage1/train_stage1.py  dan jalankan dari ROOT proyek:

    # uji cepat dulu: 1 fold, 2 epoch
    python src/stage1/train_stage1.py --config configs/stage1_baseline.yaml --folds 0 --epochs 2 --name smoke

    # run penuh (5 fold)
    python src/stage1/train_stage1.py --config configs/stage1_baseline.yaml

Tiap fold: latih di train, pilih best.pt dengan valid fold, lalu evaluasi sekali di test fold.
Fold yang sudah punya best.pt dilewati (aman dilanjutkan setelah crash); pakai --force untuk melatih ulang.
Keluaran:
    runs/stage1/<name>/fold_k/      bobot dan log training
    results/stage1/<name>.csv       metrik test per fold + rata-rata dan simpangan baku
    results/stage1/<name>_info.json versi library, GPU, hash commit Git, konfigurasi
"""
import argparse
import csv
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

METRIC_KEYS = {
    "box_P": "metrics/precision(B)",
    "box_R": "metrics/recall(B)",
    "box_mAP50": "metrics/mAP50(B)",
    "box_mAP50-95": "metrics/mAP50-95(B)",
    "mask_P": "metrics/precision(M)",
    "mask_R": "metrics/recall(M)",
    "mask_mAP50": "metrics/mAP50(M)",
    "mask_mAP50-95": "metrics/mAP50-95(M)",
}


def git_info():
    def run(*cmd):
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except Exception:
        return {"commit": None, "dirty": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", type=int, nargs="*", help="subset fold, mis. --folds 0 1")
    ap.add_argument("--epochs", type=int, help="timpa epochs dari config (untuk uji cepat)")
    ap.add_argument("--name", help="timpa nama eksperimen dari config")
    ap.add_argument("--force", action="store_true", help="latih ulang walau best.pt sudah ada")
    args = ap.parse_args()

    import torch
    import ultralytics
    from ultralytics import YOLO

    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.name:
        cfg["name"] = args.name
    name = cfg["name"]
    folds = args.folds if args.folds else list(range(cfg["n_folds"]))

    out_dir = ROOT / "runs" / "stage1" / name
    res_dir = ROOT / "results" / "stage1"
    res_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "git": git_info(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (res_dir / f"{name}_info.json").write_text(json.dumps(info, indent=2))
    print(f"Eksperimen {name} | fold {folds} | GPU: {info['gpu']} | ultralytics {info['ultralytics']}")

    rows = []
    for k in folds:
        data = ROOT / cfg["folds_dir"] / f"fold_{k}" / "data.yaml"
        if not data.exists():
            sys.exit(f"Tidak ada {data}. Jalankan make_folds.py dulu.")
        best = out_dir / f"fold_{k}" / "weights" / "best.pt"

        train_sec = None
        if best.exists() and not args.force:
            print(f"[fold {k}] best.pt sudah ada, training dilewati")
        else:
            t0 = time.time()
            model = YOLO(cfg["model"])
            model.train(
                data=str(data),
                single_cls=True,
                imgsz=cfg["imgsz"],
                epochs=cfg["epochs"],
                batch=cfg["batch"],
                workers=cfg["workers"],
                patience=cfg["patience"],
                seed=cfg["seed"],
                project=str(out_dir),
                name=f"fold_{k}",
                exist_ok=True,
                **(cfg.get("train_args") or {}),
            )
            train_sec = round(time.time() - t0)

        # Evaluasi satu kali di test fold, memakai best.pt (dipilih dari valid fold)
        m = YOLO(str(best)).val(
            data=str(data),
            split="test",
            single_cls=True,
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            workers=cfg["workers"],
            conf=cfg.get("eval_conf", 0.001),
            iou=cfg.get("eval_iou", 0.7),
            project=str(out_dir),
            name=f"fold_{k}_test",
            exist_ok=True,
            plots=False,
        )
        d = m.results_dict
        row = {"fold": k, "train_sec": train_sec}
        row.update({col: round(float(d[key]), 4) for col, key in METRIC_KEYS.items()})
        rows.append(row)
        print(f"[fold {k}] test mask mAP50={row['mask_mAP50']} mAP50-95={row['mask_mAP50-95']} R={row['mask_R']}")

    cols = ["fold", "train_sec"] + list(METRIC_KEYS)
    with open(res_dir / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
        if len(rows) > 1:
            mean = {"fold": "mean"}
            std = {"fold": "std"}
            for c in METRIC_KEYS:
                vals = [r[c] for r in rows]
                mean[c] = round(statistics.mean(vals), 4)
                std[c] = round(statistics.stdev(vals), 4)
            w.writerow(mean)
            w.writerow(std)
    print(f"\nHasil: {res_dir / (name + '.csv')}")


if __name__ == "__main__":  # wajib di Windows agar DataLoader tidak error
    main()
