"""Training Stage 2 dengan Soft-Masking (berbasis poligon/masker sel) + Decoupled Classifier Re-training (cRT).

Varian dari src/stage2/train_stage2.py (file asli tidak diubah). Kompatibel 100% dengan compare_architectures.py.
    python src/stage2/train_stage2_masked_crt.py --config configs/stage2_c12_softmask_crt.yaml --folds 0 --epochs 2 --name smoke_s2_crt
    python src/stage2/train_stage2_masked_crt.py --config configs/stage2_c12_softmask_crt.yaml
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

import cv2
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
            xs = np.array(p[1::2], dtype=np.float32) * wd
            ys = np.array(p[2::2], dtype=np.float32) * ht
            pts = np.stack([xs, ys], 1)
            cells.append((len(imgs) - 1, int(p[0]), float((xs.min() + xs.max()) / 2), float((ys.min() + ys.max()) / 2),
                          float(xs.max() - xs.min()), float(ys.max() - ys.min()), img_path.name, k, pts))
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
    ap.add_argument("--epochs", type=int, help="timpa total epoch (untuk smoke test)")
    ap.add_argument("--name")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torchvision
    from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
    from torchvision import transforms as T

    cfg = yaml.safe_load(open(args.config))
    if args.epochs:
        cfg["epochs"] = args.epochs
        if cfg.get("crt_stage2_epochs", 0) > 0:
            cfg["crt_stage2_epochs"] = min(cfg["crt_stage2_epochs"], args.epochs)
    if args.name:
        cfg["name"] = args.name
    name = cfg["name"]
    folds = args.folds if args.folds else list(range(cfg["n_folds"]))
    W, S = cfg["window"], cfg["input_size"]
    alpha_bg = cfg.get("alpha_bg", None)
    mask_dilate = int(cfg.get("mask_dilate", 3))
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * mask_dilate + 1, 2 * mask_dilate + 1)) if mask_dilate > 0 else None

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
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
    }
    (res_dir / f"{name}_info.json").write_text(json.dumps(info, indent=2))
    print(f"Eksperimen {name} | fold {folds} | alpha_bg={alpha_bg} dilate={mask_dilate} | cRT_ep={cfg.get('crt_stage2_epochs', 0)}")

    class CellDataset(Dataset):
        def __init__(self, imgs, cells, train):
            self.imgs, self.cells, self.train = imgs, cells, train
            self.jitter = cfg["jitter"] if train else 0.0
            self.color = T.ColorJitter(brightness=0.2, saturation=0.15, hue=0.03) if (train and cfg.get("color_aug", True)) else None

        def __len__(self):
            return len(self.cells)

        def __getitem__(self, i):
            ii, cls, cx, cy, bw, bh, _, _, pts = self.cells[i]
            if self.jitter > 0:
                cx += random.uniform(-self.jitter, self.jitter) * bw
                cy += random.uniform(-self.jitter, self.jitter) * bh
            x0 = int(round(cx)) - W // 2 + W
            y0 = int(round(cy)) - W // 2 + W
            crop = self.imgs[ii][y0:y0 + W, x0:x0 + W]
            if alpha_bg is not None and alpha_bg < 1.0:
                ox, oy = x0 - W, y0 - W
                rel = np.round(pts - np.array([[ox, oy]], dtype=np.float32)).astype(np.int32)
                m = np.zeros((W, W), dtype=np.uint8)
                cv2.fillPoly(m, [rel], 1)
                if dil_kernel is not None:
                    m = cv2.dilate(m, dil_kernel, iterations=1)
                w = float(alpha_bg) + (1.0 - float(alpha_bg)) * m.astype(np.float32)[..., None]
                crop = np.clip(crop.astype(np.float32) * w, 0, 255).astype(np.uint8)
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
        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if cfg.get("pretrained", True) else None
        m = torchvision.models.mobilenet_v3_small(weights=weights)
        last = m.classifier[3]
        assert isinstance(last, nn.Linear)
        m.classifier[3] = nn.Linear(last.in_features, n_classes)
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

    def train_loop(model, tr_ld, va_ld, crit, opt, sched, epochs, patience, n, tag):
        scaler = torch.amp.grad_scaler.GradScaler("cuda", enabled=use_amp)
        best_val, best_ep, best_state, bad = -1.0, 0, None, 0
        for ep in range(1, epochs + 1):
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
            print(f"[{tag}] ep {ep:>3}/{epochs} loss {tot / cnt:.4f} | val acc {mv['acc']:.3f} bal {mv['bal_acc']:.3f} macroF1 {mv['macro_f1']:.3f}")
            if mv["macro_f1"] > best_val:
                best_val, best_ep, bad = mv["macro_f1"], ep, 0
                best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    print(f"[{tag}] early stopping di epoch {ep} (tertinggi epoch {best_ep})")
                    break
        return best_val, best_ep, best_state

    rows, oof_rows = [], []
    pooled_y, pooled_p = [], []
    names = None

    for k in folds:
        fold_dir = ROOT / cfg["folds_dir"] / f"fold_{k}"
        if names is None:
            ynames = yaml.safe_load(open(fold_dir / "data.yaml"))["names"]
            names = [ynames[i] for i in sorted(ynames)] if isinstance(ynames, dict) else list(ynames)
        n = len(names)

        t0 = time.time()
        tr_imgs, tr_cells = load_split(fold_dir / "train.txt", W)
        va_imgs, va_cells = load_split(fold_dir / "val.txt", W)
        te_imgs, te_cells = load_split(fold_dir / "test.txt", W)
        print(f"[fold {k}] sel train/val/test = {len(tr_cells)}/{len(va_cells)}/{len(te_cells)} (muat {time.time() - t0:.0f}s)")

        bs, nw = cfg["batch"], cfg.get("workers", 0)
        tr_ds = CellDataset(tr_imgs, tr_cells, True)
        mk = lambda ds, shuffle, sampler=None: DataLoader(
            ds, batch_size=bs, shuffle=shuffle if sampler is None else False, sampler=sampler,
            num_workers=nw, persistent_workers=nw > 0, pin_memory=device.type == "cuda",
            drop_last=(shuffle or sampler is not None) and len(ds) >= 2 * bs,
        )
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
            model.load_state_dict(torch.load(best_pt, map_location=device, weights_only=False)["state_dict"])
        else:
            t1 = time.time()
            # Tahap 1: Representation learning
            counts = np.bincount([c[1] for c in tr_cells], minlength=n).astype(float)
            cw1_pow = float(cfg.get("class_weight_power", 0.0))
            if cw1_pow > 0:
                cw1 = 1.0 / np.power(np.maximum(counts, 1.0), cw1_pow)
                cw1 = torch.tensor(cw1 / cw1.mean(), dtype=torch.float32, device=device)
            else:
                cw1 = None
            crit1 = nn.CrossEntropyLoss(weight=cw1, label_smoothing=float(cfg.get("label_smoothing", 0.05)))
            opt1 = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
            sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=cfg["epochs"])
            best_val, best_ep, best_state = train_loop(
                model, tr_ld, va_ld, crit1, opt1, sched1, cfg["epochs"], cfg["patience"], n, f"fold {k} S1"
            )
            assert best_state is not None
            model.load_state_dict(best_state)

            # Tahap 2: cRT (freeze backbone, re-train classifier dengan class-balanced sampler)
            crt_ep = int(cfg.get("crt_stage2_epochs", 0))
            if crt_ep > 0:
                for p in model.features.parameters():
                    p.requires_grad = False
                sample_w = np.array([1.0 / (max(counts[c[1]], 1.0) ** float(cfg.get("crt_sampler_power", 0.5))) for c in tr_cells], dtype=np.float64)
                sampler = WeightedRandomSampler(torch.from_numpy(sample_w), num_samples=len(tr_cells), replacement=True)
                tr_ld_crt = mk(tr_ds, False, sampler=sampler)
                crit2 = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("crt_label_smoothing", 0.0)))
                opt2 = torch.optim.AdamW(model.classifier.parameters(), lr=float(cfg.get("crt_lr", 5e-4)), weight_decay=cfg["weight_decay"])
                sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=crt_ep)
                v2, ep2, st2 = train_loop(
                    model, tr_ld_crt, va_ld, crit2, opt2, sched2, crt_ep, cfg.get("crt_patience", 8), n, f"fold {k} cRT"
                )
                if st2 is not None and v2 > best_val:
                    best_val, best_ep, best_state = v2, ep2, st2
                    print(f"[fold {k}] cRT menaikkan val macro-F1 -> {best_val:.4f}")
                else:
                    print(f"[fold {k}] cRT tidak melampaui S1 ({v2:.4f} vs {best_val:.4f}), pakai bobot S1")
                model.load_state_dict(best_state)

            train_sec = round(time.time() - t1)
            torch.save({"state_dict": best_state, "cfg": cfg, "classes": names}, best_pt)
            best_val = round(best_val, 4)

        yt, pt = predict(model, te_ld)
        pred = pt.argmax(1)
        mt = metrics_from(yt, pred, n)[0]
        rows.append({"fold": k, "train_sec": train_sec, "best_epoch": best_ep, "val_macro_f1": best_val,
                     **{kk: round(float(vv), 4) for kk, vv in mt.items()}})
        print(f"[fold {k}] TEST acc {mt['acc']:.4f} bal_acc {mt['bal_acc']:.4f} macroF1 {mt['macro_f1']:.4f} wF1 {mt['weighted_f1']:.4f}")

        for c, yy, pp, pr in zip(te_cells, yt, pred, pt):
            oof_rows.append([k, c[6], c[7], int(yy), int(pp), round(float(pr[pp]), 4)] + [round(float(v), 4) for v in pr])
        pooled_y.append(yt)
        pooled_p.append(pred)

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


if __name__ == "__main__":
    main()
