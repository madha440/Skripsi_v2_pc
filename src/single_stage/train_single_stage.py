"""Single-stage MTL (deteksi + segmentasi + klasifikasi 13 kelas dalam satu model YOLO11-seg), 5-fold CV.

Letakkan di  src/single_stage/train_single_stage.py  dan jalankan dari ROOT proyek:

    # uji cepat: 1 fold, 2 epoch
    python src/single_stage/train_single_stage.py --config configs/single_stage_mtl.yaml --folds 0 --epochs 2 --name smoke_mtl

    # run penuh (5 fold)
    python src/single_stage/train_single_stage.py --config configs/single_stage_mtl.yaml

Dua modifikasi terhadap YOLO11-seg standar (keduanya bisa dimatikan di config untuk baseline polos):
  1. cls_head: cabang klasifikasi diperkuat menara khusus (jalur fitur sendiri dari neck di tiap skala P3/P4/P5):
     cls_mode "extend" (bawaan) menyisipkan blok residual Conv 3x3 (berinisialisasi identitas) ke cabang kelas pretrained;
     cls_mode "replace" mengganti seluruh cabang dengan menara baru. Cabang box/mask tidak diubah.
     (Head YOLO11 sudah memisahkan cabang box dan kelas; modifikasi ini memberi cabang kelas kapasitas dan
     atensi sendiri.)
  2. weighted_loss: BCE klasifikasi memakai pos_weight per kelas = min((n_maks / n_kelas)^power, class_weight_max),
     dihitung dari sel di train fold.

Tiap fold: latih di train, pilih best.pt dengan valid fold, evaluasi sekali di test fold.
Fold yang sudah punya best.pt dilewati; pakai --force untuk melatih ulang.
Keluaran:
    runs/single_stage/<name>/fold_k/       bobot dan log training
    results/single_stage/<name>.csv        metrik test per fold + rata-rata dan simpangan baku
    results/single_stage/<name>_perclass.csv  P/R/AP per kelas per fold (mask)
    results/single_stage/<name>_info.json  versi library, GPU, hash commit Git, konfigurasi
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

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
STATE: dict[str, list[float] | None] = {"pos_weight": None}  # diisi per fold sebelum training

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


def cell_counts(txt_path, n):
    """Jumlah sel per kelas dari label gambar-gambar di daftar txt (train fold)."""
    counts = np.zeros(n)
    for line in open(txt_path):
        line = line.strip()
        if not line:
            continue
        p = Path(line)
        lbl = p.parent.parent / "labels" / (p.stem + ".txt")
        for ln in open(lbl):
            t = ln.split()
            if len(t) >= 5:
                counts[int(t[0])] += 1
    return counts


def install_weighted_bce():
    """Pasang pos_weight per kelas pada BCE klasifikasi v8SegmentationLoss (aktif bila STATE['pos_weight'] terisi)."""
    import torch
    import torch.nn as nn
    import ultralytics.utils.loss as L

    if getattr(L.v8SegmentationLoss, "_mtl_patched", False):
        return
    orig_init = L.v8SegmentationLoss.__init__

    def patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        w = STATE["pos_weight"]
        if w is not None:
            self.bce = nn.BCEWithLogitsLoss(
                reduction="none", pos_weight=torch.tensor(w, dtype=torch.float32, device=self.device)
            )
            print(f"[MTL] pos_weight aktif di loss klasifikasi: min {min(w):.2f}, maks {max(w):.2f}")

    L.v8SegmentationLoss.__init__ = patched_init
    setattr(L.v8SegmentationLoss, "_mtl_patched", True)


def add_cls_tower(model, mode, channels, attention):
    """Perkuat cabang klasifikasi (cv3) head Segment dengan menara khusus; cabang box/mask tidak disentuh.

    mode "extend" : pertahankan dua blok pretrained cabang kelas, lalu sisipkan blok residual Conv 3x3
                    (+ channel attention opsional) sebelum prediktor 1x1. Blok tambahan diinisialisasi sebagai
                    IDENTITAS (gamma BN terakhir = 0; atensi mendekati 1), jadi model mulai persis seperti YOLO
                    biasa lalu belajar memakai kapasitas tambahan. (Disarankan.)
    mode "replace": ganti seluruh cabang dengan menara baru (Conv 3x3 -> DWConv+Conv 1x1 -> attention -> 1x1)
                    selebar `channels`. Semua bobot cabang kelas mulai dari nol; belajar jauh lebih lambat
                    pada anggaran training kecil.
    """
    import torch.nn as nn
    from ultralytics.nn.modules import Bottleneck, ChannelAttention, Conv, DWConv
    from ultralytics.utils.torch_utils import initialize_weights

    head = model.model[-1]
    try:
        in_ch = [seq[0].conv.in_channels for seq in head.cv2]  # channel input tiap skala (dari cabang box)
        nc = head.nc
        assert len(head.cv3) == len(in_ch) and isinstance(head.cv3[0][-1], nn.Conv2d)
    except Exception as e:  # versi Ultralytics dengan struktur head berbeda
        raise RuntimeError(f"Struktur head Segment tidak dikenali, tidak bisa memasang cls_head: {e}")

    towers = nn.ModuleList()
    for i, c_in in enumerate(in_ch):
        if mode == "extend":
            orig = head.cv3[i]  # Sequential(blok1, blok2, Conv2d prediktor)
            c3 = orig[-1].in_channels
            blk = Bottleneck(c3, c3, shortcut=True, e=0.5)  # x + Conv3x3(Conv3x3(x))
            initialize_weights(blk)
            nn.init.zeros_(blk.cv2.bn.weight)  # cabang residual keluar 0 saat awal -> blok = identitas
            nn.init.zeros_(blk.cv2.bn.bias)
            extra: list[nn.Module] = [blk]
            if attention:
                att = ChannelAttention(c3)
                assert att.fc.bias is not None
                nn.init.zeros_(att.fc.weight)
                nn.init.constant_(att.fc.bias, 4.0)  # sigmoid(4) ~ 0.98 -> hampir identitas saat awal
                extra.append(att)
            towers.append(nn.Sequential(orig[0], orig[1], *extra, orig[-1]))
        elif mode == "replace":
            layers = [Conv(c_in, channels, 3), DWConv(channels, channels, 3), Conv(channels, channels, 1)]
            if attention:
                layers.append(ChannelAttention(channels))
            layers.append(nn.Conv2d(channels, nc, 1))
            t = nn.Sequential(*layers)
            initialize_weights(t)
            towers.append(t)
        else:
            raise ValueError(f"cls_mode harus 'extend' atau 'replace', bukan {mode!r}")
    head.cv3 = towers
    head.bias_init()
    return model


def make_trainer(cfg):
    from ultralytics.models.yolo.segment import SegmentationTrainer

    class MTLTrainer(SegmentationTrainer):
        def get_model(self, *args, **kwargs):
            model = super().get_model(*args, **kwargs)
            if cfg.get("cls_head", True):
                mode = cfg.get("cls_mode", "extend")
                add_cls_tower(model, mode, cfg.get("cls_channels", 128), cfg.get("cls_attention", True))
                print(f"[MTL] cls_head terpasang: mode {mode}, atensi {cfg.get('cls_attention', True)}")
            return model

    return MTLTrainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument("--force", action="store_true")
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

    out_dir = ROOT / "runs" / "single_stage" / name
    res_dir = ROOT / "results" / "single_stage"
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

    install_weighted_bce()
    Trainer = make_trainer(cfg)

    rows, class_rows = [], []
    for k in folds:
        data = ROOT / cfg["folds_dir"] / f"fold_{k}" / "data.yaml"
        if not data.exists():
            sys.exit(f"Tidak ada {data}. Jalankan make_folds.py dulu.")
        ynames = yaml.safe_load(open(data))["names"]
        names = [ynames[i] for i in sorted(ynames)] if isinstance(ynames, dict) else list(ynames)
        n = len(names)

        if cfg.get("weighted_loss", True):
            counts = cell_counts(data.parent / "train.txt", n)
            w = np.minimum((counts.max() / np.maximum(counts, 1)) ** cfg.get("class_weight_power", 0.5),
                           cfg.get("class_weight_max", 10.0))
            STATE["pos_weight"] = [float(x) for x in w]
        else:
            STATE["pos_weight"] = None

        best = out_dir / f"fold_{k}" / "weights" / "best.pt"
        train_sec = None
        if best.exists() and not args.force:
            print(f"[fold {k}] best.pt sudah ada, training dilewati")
        else:
            t0 = time.time()
            model = YOLO(cfg["model"])
            model.train(
                data=str(data),
                trainer=Trainer,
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

        best_model = YOLO(str(best))
        assert isinstance(best_model.model, torch.nn.Module)
        n_params = sum(q.numel() for q in best_model.model.parameters())
        try:
            from ultralytics.utils.torch_utils import get_flops

            gflops = float(get_flops(best_model.model, imgsz=640))  # selalu di 640 agar bisa dibandingkan
        except Exception:
            gflops = float("nan")
        m = best_model.val(
            data=str(data),
            split="test",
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
        row = {"fold": k, "train_sec": train_sec, "params_M": round(n_params / 1e6, 3), "gflops": round(gflops, 2)}
        row.update({col: round(float(d[key]), 4) for col, key in METRIC_KEYS.items()})
        rows.append(row)
        for i, ci in enumerate(m.seg.ap_class_index):
            p, r, ap50, ap = m.seg.class_result(i)
            class_rows.append([k, names[int(ci)], round(float(p), 4), round(float(r), 4), round(float(ap50), 4), round(float(ap), 4)])
        print(f"[fold {k}] test mask mAP50={row['mask_mAP50']} mAP50-95={row['mask_mAP50-95']} R={row['mask_R']} "
              f"(params {row['params_M']}M, {row['gflops']} GFLOPs)")

    cols = ["fold", "train_sec", "params_M", "gflops"] + list(METRIC_KEYS)
    with open(res_dir / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
        if len(rows) > 1:
            mean, std = {"fold": "mean"}, {"fold": "std"}
            for c in METRIC_KEYS:
                vals = [r[c] for r in rows]
                mean[c], std[c] = round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4)
            w.writerow(mean)
            w.writerow(std)

    with open(res_dir / f"{name}_perclass.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "kelas", "mask_P", "mask_R", "mask_AP50", "mask_AP50-95"])
        w.writerows(class_rows)

    print(f"\nRata-rata mask AP50-95 per kelas ({len(folds)} fold):")
    for nm in dict.fromkeys(r[1] for r in class_rows):
        vals = [r[5] for r in class_rows if r[1] == nm]
        print(f"  {nm:<16}{statistics.mean(vals):>8.3f}")
    print(f"\nHasil: {res_dir / (name + '.csv')}")


if __name__ == "__main__":  # wajib di Windows agar DataLoader tidak error
    main()
