"""Training Stage 2 dengan backbone timm (MobileNetV4-Conv-Small), 5-fold CV.

Salinan src/stage2/train_stage2.py; SATU-SATUNYA perbedaan adalah build_model (timm, key config `backbone` dan
`drop_rate`) dan pencatatan versi timm. Data, split fold, augmentasi, loss, optimizer, scheduler, early stopping sama.

    # uji cepat: 1 fold, 2 epoch
    python src/stage2/train_stage2_mnv4.py --config configs/stage2_inp224_ls01_mnv4.yaml --folds 0 --epochs 2 --name smoke_mnv4

    # run penuh (5 fold)
    python src/stage2/train_stage2_mnv4.py --config configs/stage2_inp224_ls01_mnv4.yaml

Desain:
  * Input = jendela berukuran TETAP (window x window piksel pada gambar 640 hasil Fit) yang berpusat
    di sel, lalu diperbesar seragam ke input_size. Skala seragam -> ukuran sel tetap terbaca
    (penting untuk Macrocyte vs Microcyte). Sel di tepi diberi padding hitam.
  * Training: pusat jendela digeser acak +-jitter x ukuran box GT (meniru ketidaksempurnaan box
    Stage 1), ditambah flip/rotasi 90 derajat dan jitter warna ringan. Evaluasi: tanpa jitter.
  * Per fold: latih di train, pilih bobot terbaik dengan macro-F1 valid fold, uji sekali di test fold.
  * Loss berbobot: bobot kelas = 1 / frekuensi^class_weight_power (dinormalkan, rata-rata 1).

Keluaran:
    runs/stage2/<name>/fold_k/best.pt        bobot + konfigurasi + nama kelas
    results/stage2/<name>.csv                metrik test per fold + rata-rata dan simpangan baku
    results/stage2/<name>_oof.csv            prediksi out-of-fold tiap sel (untuk metrik gabungan, bootstrap CI)
    results/stage2/<name>_pooled_perclass.csv  P/R/F1 per kelas dari gabungan semua fold
    results/stage2/<name>_info.json          versi library, GPU, hash commit Git, konfigurasi
"""
import argparse
import csv
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def git_info():
    def run(*cmd):
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except Exception:
        return {"commit": None, "dirty": None}


def load_split(txt_path, pad):
    """Baca daftar gambar (train.txt/val.txt/test.txt) dan label polygon-nya.

    Mengembalikan (imgs, cells). imgs: array uint8 yang sudah diberi padding hitam sebesar pad.
    cells: list (img_idx, kelas, cx, cy, lebar, tinggi, nama_gambar, indeks_baris) dalam piksel.
    """
    imgs, cells = [], []
    for line in open(txt_path):
        line = line.strip()
        if not line:
            continue
        img_path = Path(line)
        arr = np.asarray(Image.open(img_path).convert("RGB"))
        ht, wd = arr.shape[:2]
        imgs.append(np.pad(arr, ((pad, pad), (pad, pad), (0, 0))))
        lbl = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
        k = 0
        for ln in open(lbl):
            p = ln.split()
            if len(p) < 7:
                continue
            xs = np.array(p[1::2], dtype=float) * wd
            ys = np.array(p[2::2], dtype=float) * ht
            cells.append((len(imgs) - 1, int(p[0]), (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2,
                          xs.max() - xs.min(), ys.max() - ys.min(), img_path.name, k))
            k += 1
    return imgs, cells


def metrics_from(y, p, n):
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1).astype(float)
    npred = cm.sum(0).astype(float)
    rec = np.divide(tp, sup, out=np.zeros(n), where=sup > 0)
    prec = np.divide(tp, npred, out=np.zeros(n), where=npred > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n), where=(prec + rec) > 0)
    m = sup > 0
    summary = {
        "acc": tp.sum() / cm.sum(),
        "bal_acc": rec[m].mean(),
        "macro_f1": f1[m].mean(),
        "weighted_f1": (f1 * sup).sum() / sup.sum(),
    }
    return summary, prec, rec, f1, sup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument("--force", action="store_true", help="latih ulang walau best.pt sudah ada")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torchvision
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T

    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.name:
        cfg["name"] = args.name
    name = cfg["name"]
    folds = args.folds if args.folds else list(range(cfg["n_folds"]))
    W, S = cfg["window"], cfg["input_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"

    out_dir = ROOT / "runs" / "stage2" / name
    res_dir = ROOT / "results" / "stage2"
    res_dir.mkdir(parents=True, exist_ok=True)

    info = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "git": git_info(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": __import__("timm").__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }
    (res_dir / f"{name}_info.json").write_text(json.dumps(info, indent=2))
    print(f"Eksperimen {name} | fold {folds} | device {device} | window {W} -> input {S}")

    class CellDataset(Dataset):
        def __init__(self, imgs, cells, train):
            self.imgs, self.cells, self.train = imgs, cells, train
            self.jitter = cfg["jitter"] if train else 0.0
            self.color = T.ColorJitter(brightness=0.2, saturation=0.15, hue=0.03) if (train and cfg.get("color_aug", True)) else None

        def __len__(self):
            return len(self.cells)

        def __getitem__(self, i):
            ii, cls, cx, cy, bw, bh = self.cells[i][:6]
            if self.jitter > 0:
                cx += random.uniform(-self.jitter, self.jitter) * bw
                cy += random.uniform(-self.jitter, self.jitter) * bh
            x0 = int(round(cx)) - W // 2 + W  # + W karena gambar diberi padding sebesar W
            y0 = int(round(cy)) - W // 2 + W
            crop = self.imgs[ii][y0:y0 + W, x0:x0 + W]
            if self.train:
                crop = np.rot90(crop, random.randint(0, 3))
                if random.random() < 0.5:
                    crop = crop[:, ::-1]
            im = Image.fromarray(np.ascontiguousarray(crop))
            if self.color is not None:
                im = self.color(im)
            im = im.resize((S, S), Image.Resampling.BILINEAR)
            x = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
            x = (x - MEAN) / STD
            return torch.from_numpy(x), cls

    def build_model(n_classes):
        # Satu-satunya perbedaan terhadap train_stage2.py: backbone timm (bobot ImageNet), head Linear baru n_classes
        # dengan dropout drop_rate (V3 torchvision memakai Dropout(0.2)). Data, augmentasi, loss, optimizer: tidak berubah.
        import timm

        m = timm.create_model(cfg["backbone"], pretrained=bool(cfg.get("pretrained", True)),
                              num_classes=n_classes, drop_rate=float(cfg.get("drop_rate", 0.2)))
        assert isinstance(m.get_classifier(), nn.Linear) and m.get_classifier().out_features == n_classes
        return m

    @torch.no_grad()
    def predict(model, loader):
        model.eval()
        ys, ps = [], []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            ps.append(torch.softmax(logits.float(), 1).cpu().numpy())
            ys.append(np.asarray(y))
        return np.concatenate(ys), np.concatenate(ps)

    def seed_all(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    rows, oof_rows = [], []
    pooled_y, pooled_p = [], []
    names = None

    for k in folds:
        fold_dir = ROOT / cfg["folds_dir"] / f"fold_{k}"
        if not (fold_dir / "train.txt").exists():
            sys.exit(f"Tidak ada {fold_dir}/train.txt. Jalankan make_folds.py dulu.")
        if names is None:
            ynames = yaml.safe_load(open(fold_dir / "data.yaml"))["names"]
            names = [ynames[i] for i in sorted(ynames)] if isinstance(ynames, dict) else list(ynames)
        n = len(names)

        t0 = time.time()
        tr_imgs, tr_cells = load_split(fold_dir / "train.txt", W)
        va_imgs, va_cells = load_split(fold_dir / "val.txt", W)
        te_imgs, te_cells = load_split(fold_dir / "test.txt", W)
        print(f"[fold {k}] sel train/val/test = {len(tr_cells)}/{len(va_cells)}/{len(te_cells)} (muat data {time.time() - t0:.0f}s)")

        bs, nw = cfg["batch"], cfg.get("workers", 0)
        tr_ds = CellDataset(tr_imgs, tr_cells, True)
        mk = lambda ds, shuffle: DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=nw,
                                            persistent_workers=nw > 0, pin_memory=device.type == "cuda",
                                            drop_last=shuffle and len(ds) >= 2 * bs)
        tr_ld = mk(tr_ds, True)
        va_ld = mk(CellDataset(va_imgs, va_cells, False), False)
        te_ld = mk(CellDataset(te_imgs, te_cells, False), False)

        run_dir = out_dir / f"fold_{k}"
        run_dir.mkdir(parents=True, exist_ok=True)
        best_pt = run_dir / "best.pt"

        seed_all(cfg["seed"])
        model = build_model(n).to(device)
        train_sec, best_ep, best_val = None, None, None

        if best_pt.exists() and not args.force:
            print(f"[fold {k}] best.pt sudah ada, training dilewati")
            model.load_state_dict(torch.load(best_pt, map_location=device)["state_dict"])
        else:
            counts = np.bincount([c[1] for c in tr_cells], minlength=n).astype(float)
            cw = 1.0 / np.power(np.maximum(counts, 1.0), cfg.get("class_weight_power", 0.5))
            cw = cw / cw.mean()
            crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device),
                                       label_smoothing=cfg.get("label_smoothing", 0.0))
            opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
            scaler = torch.amp.grad_scaler.GradScaler("cuda", enabled=use_amp)

            t1 = time.time()
            best_val, best_ep, best_state, bad = -1.0, 0, None, 0
            for ep in range(1, cfg["epochs"] + 1):
                model.train()
                tot, cnt = 0.0, 0
                for x, y in tr_ld:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                        loss = crit(model(x), y)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    tot += loss.item() * len(y)
                    cnt += len(y)
                sched.step()
                yv, pv = predict(model, va_ld)
                mv = metrics_from(yv, pv.argmax(1), n)[0]
                print(f"[fold {k}] ep {ep:>3}/{cfg['epochs']} loss {tot / cnt:.4f} | val acc {mv['acc']:.3f} macroF1 {mv['macro_f1']:.3f}")
                if mv["macro_f1"] > best_val:
                    best_val, best_ep, bad = mv["macro_f1"], ep, 0
                    best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= cfg["patience"]:
                        print(f"[fold {k}] early stopping di epoch {ep} (terbaik epoch {best_ep})")
                        break
            train_sec = round(time.time() - t1)
            assert best_state is not None, "tidak ada epoch yang selesai (epochs = 0?)"
            model.load_state_dict(best_state)
            torch.save({"state_dict": best_state, "cfg": cfg, "classes": names}, best_pt)
            best_val = round(best_val, 4)

        # Uji sekali di test fold (tanpa jitter)
        yt, pt = predict(model, te_ld)
        pred = pt.argmax(1)
        mt = metrics_from(yt, pred, n)[0]
        rows.append({"fold": k, "train_sec": train_sec, "best_epoch": best_ep, "val_macro_f1": best_val,
                     **{kk: round(float(vv), 4) for kk, vv in mt.items()}})
        print(f"[fold {k}] TEST acc {mt['acc']:.4f} bal_acc {mt['bal_acc']:.4f} macroF1 {mt['macro_f1']:.4f}")

        for c, yy, pp, pr in zip(te_cells, yt, pred, pt):
            oof_rows.append([k, c[6], c[7], int(yy), int(pp), round(float(pr[pp]), 4)] + [round(float(v), 4) for v in pr])
        pooled_y.append(yt)
        pooled_p.append(pred)

    if names is None:
        sys.exit("Tidak ada fold yang diproses.")

    cols = ["fold", "train_sec", "best_epoch", "val_macro_f1", "acc", "bal_acc", "macro_f1", "weighted_f1"]
    with open(res_dir / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
        if len(rows) > 1:
            mean, std = {"fold": "mean"}, {"fold": "std"}
            for c in cols[4:]:
                vals = [r[c] for r in rows]
                mean[c], std[c] = round(statistics.mean(vals), 4), round(statistics.stdev(vals), 4)
            w.writerow(mean)
            w.writerow(std)

    with open(res_dir / f"{name}_oof.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "image", "cell", "true", "pred", "conf"] + [f"p_{nm}" for nm in names])
        w.writerows(oof_rows)

    yy, pp = np.concatenate(pooled_y), np.concatenate(pooled_p)
    summ, prec, rec, f1, sup = metrics_from(yy, pp, len(names))
    with open(res_dir / f"{name}_pooled_perclass.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kelas", "support", "precision", "recall", "f1"])
        for i, nm in enumerate(names):
            w.writerow([nm, int(sup[i]), round(prec[i], 4), round(rec[i], 4), round(f1[i], 4)])
    print(f"\nGabungan {len(folds)} fold: acc {summ['acc']:.4f} bal_acc {summ['bal_acc']:.4f} "
          f"macroF1 {summ['macro_f1']:.4f} weightedF1 {summ['weighted_f1']:.4f}")
    print(f"{'kelas':<16}{'n':>6}{'P':>8}{'R':>8}{'F1':>8}")
    for i, nm in enumerate(names):
        print(f"{nm:<16}{int(sup[i]):>6}{prec[i]:>8.3f}{rec[i]:>8.3f}{f1[i]:>8.3f}")
    print(f"\nHasil: {res_dir / (name + '.csv')}")


if __name__ == "__main__":  # wajib di Windows agar DataLoader tidak error
    main()
