"""5-fold single-stage MTL YOLO11m untuk vast.ai (Linux), bisa dilanjutkan (resume).

Jalankan dari ROOT proyek (disarankan di dalam tmux):

    python scripts/run_5fold_11m_vast.py
    python scripts/run_5fold_11m_vast.py --folds 0 1 --epochs 3 --name smoke_vast   # uji cepat

Perilaku:
  * Membuat daftar fold berpath Linux di data/chula_v8/folds_vast/ dari daftar fold asli
    (path Windows + CRLF di folds/ TIDAK diubah). Semua path relatif terhadap ROOT proyek
    atau dioverride lewat --data-root / env DATA_ROOT.
  * Tiap fold dijalankan sebagai subproses sendiri, log ke logs/vast_11m/<name>_fold_k.log.
  * Fold selesai (last.pt sudah di-strip = epoch -1, atau results.csv >= epochs baris) dilewati;
    fold terputus (last.pt masih berisi optimizer) dilanjutkan dengan resume dari last.pt.
  * install_weighted_bce() dipasang; pos_weight per kelas dicetak di awal tiap fold.
  * Setelah semua fold selesai: results/single_stage/<name>.csv dan <name>_perclass.csv
    (format sama dengan train_single_stage.py).
"""
import argparse
import csv
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT / "src" / "single_stage"))

import yaml  # noqa: E402

DEFAULT_CFG = ROOT / "configs" / "vast" / "single_stage_mtl_11m.yaml"


# ----------------------------------------------------------------------------- data
def prepare_folds(cfg, src_folds: Path, data_root: Path):
    """Tulis ulang daftar fold dengan path absolut Linux (LF) + data.yaml. Asli tidak disentuh."""
    dst = ROOT / cfg["folds_dir"]
    for k in range(cfg["n_folds"]):
        sk = src_folds / f"fold_{k}"
        dk = dst / f"fold_{k}"
        dk.mkdir(parents=True, exist_ok=True)
        for part in ("train", "val", "test"):
            out = []
            for line in (sk / f"{part}.txt").read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                split, sub, fn = line.replace("\\", "/").split("/")[-3:]  # mis. train/images/x.jpg
                p = data_root / split / sub / fn
                if not p.exists():
                    sys.exit(f"Gambar tidak ada: {p} (cek --data-root)")
                out.append(str(p))
            (dk / f"{part}.txt").write_text("\n".join(out) + "\n")
        y = yaml.safe_load((sk / "data.yaml").read_text())
        y = {"train": str(dk / "train.txt"), "val": str(dk / "val.txt"), "test": str(dk / "test.txt"),
             "nc": y["nc"], "names": y["names"]}
        (dk / "data.yaml").write_text(yaml.safe_dump(y, sort_keys=False))
    return dst


# ----------------------------------------------------------------------------- status
def count_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with open(csv_path, newline="") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def fold_status(out_dir: Path, k: int, epochs: int):
    """-> 'done' | 'resume' | 'fresh'."""
    import torch

    wd = out_dir / f"fold_{k}" / "weights"
    best, last = wd / "best.pt", wd / "last.pt"
    rows = count_rows(out_dir / f"fold_{k}" / "results.csv")
    if best.exists() and rows >= epochs:
        return "done", rows
    if not last.exists():
        return "fresh", rows
    ck = torch.load(last, map_location="cpu", weights_only=False)
    finished = ck.get("epoch", -1) == -1 and ck.get("optimizer") is None
    if finished and best.exists():
        return "done", rows  # selesai (termasuk early stopping sebelum 200 epoch)
    if ck.get("optimizer") is not None and ck.get("epoch", -1) >= 0:
        return "resume", rows
    return "fresh", rows


# ----------------------------------------------------------------------------- satu fold
def run_fold(args, cfg):
    import numpy as np
    import torch
    import ultralytics
    from ultralytics import YOLO

    import train_single_stage as T

    k = args.fold
    name = cfg["name"]
    out_dir = ROOT / "runs" / "single_stage" / name
    res_dir = ROOT / "results" / "single_stage"
    res_dir.mkdir(parents=True, exist_ok=True)
    data = ROOT / cfg["folds_dir"] / f"fold_{k}" / "data.yaml"
    ynames = yaml.safe_load(open(data))["names"]
    names = [ynames[i] for i in sorted(ynames)] if isinstance(ynames, dict) else list(ynames)

    # --- weighted BCE (pos_weight = min((n_maks/n_kelas)^power, maks))
    counts = T.cell_counts(data.parent / "train.txt", len(names))
    w = np.minimum((counts.max() / np.maximum(counts, 1)) ** cfg.get("class_weight_power", 0.5),
                   cfg.get("class_weight_max", 10.0))
    T.STATE["pos_weight"] = [float(x) for x in w]
    T.install_weighted_bce()
    print(f"[vast] weighted BCE AKTIF (patch terpasang={getattr(__import__('ultralytics.utils.loss', fromlist=['x']).v8SegmentationLoss, '_mtl_patched', False)})"
          f" | power={cfg.get('class_weight_power', 0.5)} max={cfg.get('class_weight_max', 10.0)}", flush=True)
    for nm, c, pw in zip(names, counts, w):
        print(f"[vast]   pos_weight {nm:<14} n={int(c):>5}  w={pw:.3f}", flush=True)
    print(f"[vast] torch {torch.__version__} | ultralytics {ultralytics.__version__} | "
          f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None} | "
          f"batch={cfg['batch']} seed={cfg['seed']} epochs={cfg['epochs']} workers={cfg['workers']}", flush=True)

    Base = T.make_trainer(cfg)

    class MTLResumeTrainer(Base):
        """Saat resume, muat ulang SEMUA bobot (termasuk menara cls) setelah menara dipasang.

        MTLTrainer.get_model memuat bobot sebelum menara cabang kelas dipasang, sehingga pada resume
        kunci cv3.* yang sudah bergeser tidak ikut termuat. Di sini state_dict EMA checkpoint dimuat
        ke model yang strukturnya sudah lengkap."""

        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if getattr(self, "resume", False) and weights is not None:
                res = model.load_state_dict(weights.float().state_dict(), strict=False)
                print(f"[vast] resume: bobot penuh dimuat | missing={len(res.missing_keys)} "
                      f"unexpected={len(res.unexpected_keys)}", flush=True)
                assert not res.missing_keys and not res.unexpected_keys, res
            return model

    status, rows = fold_status(out_dir, k, cfg["epochs"])
    last = out_dir / f"fold_{k}" / "weights" / "last.pt"
    best = out_dir / f"fold_{k}" / "weights" / "best.pt"
    print(f"[vast] fold {k}: status={status} (baris results.csv={rows})", flush=True)

    train_sec = None
    t0 = time.time()
    if status == "resume":
        YOLO(str(last)).train(resume=True, trainer=MTLResumeTrainer, workers=cfg["workers"], batch=cfg["batch"])
        train_sec = round(time.time() - t0)
    elif status == "fresh":
        YOLO(cfg["model"]).train(
            data=str(data), trainer=MTLResumeTrainer, imgsz=cfg["imgsz"], epochs=cfg["epochs"],
            batch=cfg["batch"], workers=cfg["workers"], patience=cfg["patience"], seed=cfg["seed"],
            project=str(out_dir), name=f"fold_{k}", exist_ok=True, **(cfg.get("train_args") or {}))
        train_sec = round(time.time() - t0)
    if not best.exists():
        sys.exit(f"[vast] fold {k}: best.pt tidak ada setelah training")

    # --- evaluasi test fold (sekali)
    res_json = res_dir / f"{name}_fold{k}.json"
    if res_json.exists() and status == "done":
        print(f"[vast] fold {k}: hasil test sudah ada, dilewati", flush=True)
        return
    bm = YOLO(str(best))
    n_params = sum(q.numel() for q in bm.model.parameters())
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(bm.model, imgsz=640))
    except Exception:
        gflops = float("nan")
    m = bm.val(data=str(data), split="test", imgsz=cfg["imgsz"], batch=cfg["batch"], workers=cfg["workers"],
               conf=cfg.get("eval_conf", 0.001), iou=cfg.get("eval_iou", 0.7), project=str(out_dir),
               name=f"fold_{k}_test", exist_ok=True, plots=False)
    d = m.results_dict
    row = {"fold": k, "train_sec": train_sec, "params_M": round(n_params / 1e6, 3), "gflops": round(gflops, 2)}
    row.update({c: round(float(d[key]), 4) for c, key in T.METRIC_KEYS.items()})
    cls_rows = []
    for i, ci in enumerate(m.seg.ap_class_index):
        p, r, a50, a = m.seg.class_result(i)
        cls_rows.append([k, names[int(ci)], round(float(p), 4), round(float(r), 4), round(float(a50), 4), round(float(a), 4)])
    res_json.write_text(json.dumps({"row": row, "class_rows": cls_rows}, indent=2))
    print(f"[fold {k}] test mask mAP50={row['mask_mAP50']} mAP50-95={row['mask_mAP50-95']} R={row['mask_R']}", flush=True)


# ----------------------------------------------------------------------------- agregasi
def aggregate(cfg, folds):
    import train_single_stage as T

    res_dir = ROOT / "results" / "single_stage"
    name = cfg["name"]
    rows, cls_rows = [], []
    for k in folds:
        p = res_dir / f"{name}_fold{k}.json"
        if not p.exists():
            print(f"[vast] fold {k}: hasil belum ada, agregasi dilewati")
            return
        j = json.loads(p.read_text())
        rows.append(j["row"])
        cls_rows += j["class_rows"]
    cols = ["fold", "train_sec", "params_M", "gflops"] + list(T.METRIC_KEYS)
    with open(res_dir / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
        if len(rows) > 1:
            mean, std = {"fold": "mean"}, {"fold": "std"}
            for c in T.METRIC_KEYS:
                v = [r[c] for r in rows]
                mean[c], std[c] = round(statistics.mean(v), 4), round(statistics.stdev(v), 4)
            w.writerow(mean)
            w.writerow(std)
    with open(res_dir / f"{name}_perclass.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "kelas", "mask_P", "mask_R", "mask_AP50", "mask_AP50-95"])
        w.writerows(cls_rows)
    print(f"[vast] hasil: {res_dir / (name + '.csv')}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--fold", type=int, help="(internal) jalankan satu fold di proses ini")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", min(os.cpu_count() or 4, 16))))
    ap.add_argument("--name")
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", str(ROOT / "data" / "chula_v8")))
    ap.add_argument("--src-folds", default=os.environ.get("SRC_FOLDS", str(ROOT / "data" / "chula_v8" / "folds")))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    cfg.update(batch=args.batch, seed=args.seed, epochs=args.epochs, workers=args.workers)
    if args.name:
        cfg["name"] = args.name
    folds = args.folds if args.folds else list(range(cfg["n_folds"]))
    log_dir = ROOT / "logs" / "vast_11m"

    if args.fold is not None:
        return run_fold(args, cfg)

    log_dir.mkdir(parents=True, exist_ok=True)
    prepare_folds(cfg, Path(args.src_folds), Path(args.data_root))
    (ROOT / "results" / "single_stage").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "single_stage" / f"{cfg['name']}_vast_info.json").write_text(json.dumps({
        "time": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
        "platform": platform.platform(), "config": cfg, "argv": sys.argv}, indent=2))
    print(f"[vast] ROOT={ROOT} name={cfg['name']} folds={folds} batch={cfg['batch']} seed={cfg['seed']} "
          f"epochs={cfg['epochs']} workers={cfg['workers']}", flush=True)

    for k in folds:
        log = log_dir / f"{cfg['name']}_fold{k}.log"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--config", args.config, "--fold", str(k),
               "--epochs", str(args.epochs), "--batch", str(args.batch), "--seed", str(args.seed),
               "--workers", str(args.workers), "--data-root", args.data_root, "--src-folds", args.src_folds]
        if args.name:
            cmd += ["--name", args.name]
        print(f"[vast] fold {k} -> {log}", flush=True)
        with open(log, "a") as fh:
            fh.write(f"\n===== {datetime.now().isoformat(timespec='seconds')} mulai/lanjut fold {k} =====\n")
            fh.flush()
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            sys.exit(f"[vast] fold {k} GAGAL (rc={rc}), lihat {log}. Jalankan ulang perintah yang sama untuk melanjutkan.")
    aggregate(cfg, folds)


if __name__ == "__main__":
    main()
