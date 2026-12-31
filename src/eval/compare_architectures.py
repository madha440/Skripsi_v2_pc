"""Evaluasi bersama two-stage vs single-stage dengan SATU protokol pencocokan.

Letakkan di  src/eval/compare_architectures.py  dan jalankan dari ROOT proyek:

    python src/eval/compare_architectures.py --config configs/compare.yaml
    python src/eval/compare_architectures.py --config configs/compare.yaml --folds 0   # uji cepat 1 fold

Protokol (identik untuk kedua arsitektur):
  * Gambar uji = test.txt tiap fold (out-of-fold), diprediksi oleh model fold itu sendiri.
  * Two-stage : Stage 1 (single_cls) -> crop jendela tetap di pusat box -> Stage 2.
                kelas = argmax Stage 2, skor = confidence Stage 1 x probabilitas Stage 2.
    Single-stage: kelas dan skor langsung dari model (NMS agnostik kelas = satu prediksi per sel).
  * Pencocokan prediksi ke GT memakai IoU MASK (bukan box), ambang iou_match (bawaan 0,5).
  * AP per kelas: pencocokan sadar kelas, 101 titik, AP50 dan rata-rata IoU 0,50-0,95 (dihitung per fold, lalu
    dirata-ratakan antar fold). AP agnostik kelas (hanya "sel atau bukan") mengukur kualitas lokalisasi/segmentasi.
  * Titik operasi: ambang skor tau DIPILIH di valid fold (memaksimalkan macro-F1 end-to-end), lalu dipakai di test fold.
    Pada tau itu: pencocokan agnostik kelas (skor menurun, IoU mask >= ambang), lalu
      - deteksi sel     : precision / recall / F1 (kualitas lokalisasi)
      - klasifikasi     : akurasi, balanced accuracy, macro-F1 pada sel yang cocok (kualitas pembeda kelas)
      - end-to-end      : TP = cocok DAN kelas benar; FP = prediksi bukan TP; FN = GT tidak terdeteksi benar.
  * Interval kepercayaan 95%: bootstrap atas GAMBAR (sampel ulang gambar dari seluruh test fold), berpasangan antar
    arsitektur (gambar yang sama), untuk metrik titik operasi. AP hanya dilaporkan sebagai rata-rata +- std antar fold.

Keluaran di results/compare/:
    <name>_summary.csv   metrik gabungan, CI, selisih two-stage - single-stage dengan CI-nya
    <name>_perclass.csv  AP dan P/R/F1 end-to-end per kelas untuk kedua arsitektur
    <name>_perfold.csv   tau terpilih dan metrik per fold
    <name>_info.json     konfigurasi, versi library, hash commit Git
Prediksi tersimpan di runs/compare/<name>/ (pakai --reuse untuk memakai ulang tanpa menjalankan model lagi).
"""
import argparse
import csv
import json
import pickle
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
IOU_THRS = np.linspace(0.5, 0.95, 10)
ARCHS = ("two_stage", "single_stage")
_trapz = np.trapezoid  # np.trapz dihapus di NumPy 2.x


def to_np(x):
    """Tensor (CPU/GPU) atau ndarray -> ndarray."""
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def git_info():
    def run(*cmd):
        return subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except Exception:
        return {"commit": None, "dirty": None}


# ----------------------------------------------------------------------------- data dan model
def read_list(p):
    return [Path(line.strip()) for line in open(p) if line.strip()]


def load_gt(img_path, hw):
    import cv2

    H, W = hw
    lbl = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    cls, masks = [], []
    for ln in open(lbl):
        t = ln.split()
        if len(t) < 7:
            continue
        pts = np.array(t[1:], dtype=float).reshape(-1, 2) * np.array([W, H])
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        cls.append(int(t[0]))
        masks.append(m)
    return np.array(cls, dtype=int), (np.stack(masks) if masks else np.zeros((0, H, W), np.uint8))


def mask_iou(pred, gt, dev):
    """IoU mask antara pred (tensor P,H,W) dan gt (array G,H,W) -> array (P,G)."""
    import torch

    P, G = pred.shape[0], gt.shape[0]
    if P == 0 or G == 0:
        return np.zeros((P, G), np.float32)
    g = torch.from_numpy(gt).to(dev).float().flatten(1)
    ga = g.sum(1)
    out = []
    for i in range(0, P, 100):
        p = pred[i:i + 100].to(dev).float().flatten(1)
        inter = p @ g.T
        union = p.sum(1)[:, None] + ga[None, :] - inter
        out.append((inter / union.clamp(min=1)).cpu())
    return torch.cat(out).numpy().astype(np.float32)


class Stage2Clf:
    """Klasifikator Stage 2: jendela tetap di sekitar pusat box, praproses sama persis dengan training."""

    def __init__(self, ckpt_path, dev, tta=False):
        import torch
        import torch.nn as nn
        import torchvision

        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        self.W, self.S, self.dev = ck["cfg"]["window"], ck["cfg"]["input_size"], dev
        self.n = len(ck["classes"])
        self.tta = tta
        self.alpha_bg = ck["cfg"].get("alpha_bg", None)
        self.mask_dilate = int(ck["cfg"].get("mask_dilate", 0))
        backbone = ck["cfg"].get("backbone")  # tidak ada = MobileNetV3-Small torchvision (semua run Stage 2 lama)
        if backbone:
            import timm

            m = timm.create_model(backbone, pretrained=False, num_classes=self.n)
        else:
            m = torchvision.models.mobilenet_v3_small(weights=None)
            last = m.classifier[3]
            assert isinstance(last, nn.Linear)
            m.classifier[3] = nn.Linear(last.in_features, self.n)
        m.load_state_dict(ck["state_dict"])
        self.model = m.to(dev).eval()

    def probs(self, img, centers, masks=None):
        import torch

        W, S = self.W, self.S
        pad = np.pad(img, ((W, W), (W, W), (0, 0)))
        xs = []
        for idx, (cx, cy) in enumerate(centers):
            x0, y0 = int(round(cx)) - W // 2 + W, int(round(cy)) - W // 2 + W
            crop = pad[y0:y0 + W, x0:x0 + W]
            if self.alpha_bg is not None and masks is not None:
                import cv2
                mpad = np.pad(masks[idx], ((W, W), (W, W)))
                mc = mpad[y0:y0 + W, x0:x0 + W]
                if self.mask_dilate > 0:
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.mask_dilate + 1, 2 * self.mask_dilate + 1))
                    mc = cv2.dilate((mc > 0.5).astype(np.uint8), k, iterations=1).astype(np.float32)
                w = self.alpha_bg + (1.0 - self.alpha_bg) * mc[..., None]
                crop = np.clip(crop.astype(np.float32) * w, 0, 255).astype(np.uint8)
            im = Image.fromarray(np.ascontiguousarray(crop)).resize((S, S), Image.Resampling.BILINEAR)
            xs.append((np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0 - MEAN) / STD)
        if not xs:
            return np.zeros((0, self.n), np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(xs), 256):
                b = torch.from_numpy(np.stack(xs[i:i + 256])).to(self.dev)
                if not self.tta:
                    out.append(torch.softmax(self.model(b).float(), 1).cpu().numpy())
                else:
                    views = [
                        b,
                        torch.flip(b, [3]),
                        torch.rot90(b, 1, [2, 3]),
                        torch.rot90(b, 3, [2, 3]),
                    ]
                    p = sum(torch.softmax(self.model(v).float(), 1) for v in views) / 4.0
                    out.append(p.cpu().numpy())
        return np.concatenate(out)


def run_detector(model_path, paths, cfg, kind, clf, dev):
    """Prediksi semua gambar; simpan hanya matriks IoU mask (P x G), skor, kelas, dan label GT."""
    from ultralytics import YOLO
    from ultralytics.engine.results import Results

    model = YOLO(str(model_path))
    kw = dict(imgsz=cfg["imgsz"], conf=cfg["conf_min"], iou=cfg["nms_iou"], max_det=cfg["max_det"],
              retina_masks=True, verbose=False, stream=True)
    if kind == "single":
        kw["agnostic_nms"] = cfg.get("single_agnostic_nms", True)
    images = []
    for r in model.predict(source=[str(p) for p in paths], **kw):
        assert isinstance(r, Results)
        path = Path(r.path)
        gt_cls, gt_masks = load_gt(path, r.orig_shape)
        if r.masks is None or r.boxes is None or len(r.boxes) == 0:
            conf = np.zeros(0, np.float32)
            iou = np.zeros((0, len(gt_cls)), np.float32)
            cls, score = np.zeros(0, int), conf
        else:
            conf = to_np(r.boxes.conf)
            iou = mask_iou(r.masks.data, gt_masks, dev)
            if kind == "single":
                cls, score = to_np(r.boxes.cls).astype(int), conf
            else:
                xy = to_np(r.boxes.xyxy)
                centers = np.stack([(xy[:, 0] + xy[:, 2]) / 2, (xy[:, 1] + xy[:, 3]) / 2], 1)
                masks_np = (to_np(r.masks.data) > 0.5).astype(np.float32) if clf.alpha_bg is not None else None
                pr = clf.probs(np.asarray(Image.open(path).convert("RGB")), centers, masks=masks_np)
                cls, score = pr.argmax(1), conf * pr.max(1)
        images.append({"name": path.name, "iou": iou.astype(np.float16), "score": score.astype(np.float32),
                       "cls": cls.astype(int), "conf": conf.astype(np.float32), "gt_cls": gt_cls})
    return images


# ----------------------------------------------------------------------------- metrik
def greedy_match(iou, thr):
    """iou: (P,G) dengan baris sudah terurut skor menurun. Kembalikan indeks GT per prediksi (-1 = tak cocok)."""
    P, G = iou.shape
    match = -np.ones(P, dtype=int)
    if G == 0:
        return match
    taken = np.zeros(G, bool)
    for j in range(P):
        v = np.where(taken, -1.0, iou[j])
        g = int(v.argmax())
        if v[g] >= thr:
            match[j], taken[g] = g, True
    return match


def compute_ap(recall, precision):
    """AP 101 titik gaya COCO (sama dengan Ultralytics terbaru): presisi jatuh ke 0 setelah recall maksimum tercapai."""
    mrec = np.concatenate(([0.0], recall, [recall[-1] if len(recall) else 1.0], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(_trapz(np.interp(x, mrec, mpre), x))


def collect_ap(images, nc, agnostic=False):
    scores = [[] for _ in range(nc)]
    tps = [[] for _ in range(nc)]
    ngt = np.zeros(nc, int)
    for im in images:
        iou = im["iou"].astype(np.float32)
        if agnostic:
            pc, gc, sc = np.zeros(len(im["conf"]), int), np.zeros(len(im["gt_cls"]), int), im["conf"]
        else:
            pc, gc, sc = im["cls"], im["gt_cls"], im["score"]
        for c in np.unique(np.concatenate([pc, gc])):
            di, gi = np.where(pc == c)[0], np.where(gc == c)[0]
            ngt[c] += len(gi)
            if len(di) == 0:
                continue
            di = di[np.argsort(-sc[di], kind="stable")]
            sub = iou[np.ix_(di, gi)]
            tp = np.zeros((len(di), len(IOU_THRS)), bool)
            for t, thr in enumerate(IOU_THRS):
                tp[:, t] = greedy_match(sub, thr) >= 0
            scores[c].extend(sc[di].tolist())
            tps[c].append(tp)
    return scores, tps, ngt


def ap_from(scores, tps, ngt):
    nc = len(ngt)
    ap = np.full((nc, len(IOU_THRS)), np.nan)
    for c in range(nc):
        if ngt[c] == 0:
            continue
        if not scores[c]:
            ap[c] = 0.0
            continue
        tp = np.concatenate(tps[c])[np.argsort(-np.array(scores[c]), kind="stable")]
        for t in range(len(IOU_THRS)):
            ctp, cfp = np.cumsum(tp[:, t]), np.cumsum(~tp[:, t])
            ap[c, t] = compute_ap(ctp / ngt[c], ctp / (ctp + cfp))
    return ap


def counts_at(im, tau, nc, thr, score_key="score"):
    """Vektor hitungan satu gambar pada ambang skor tau: [tp(nc), fp(nc), fn(nc), det(TP,FP,FN), confmat(nc*nc)]."""
    sc = im[score_key]
    keep = np.where(sc >= tau)[0]
    keep = keep[np.argsort(-sc[keep], kind="stable")]
    pcls, gcls = im["cls"][keep], im["gt_cls"]
    m = greedy_match(im["iou"].astype(np.float32)[keep], thr)
    tp, fp, fn, cm = np.zeros(nc), np.zeros(nc), np.zeros(nc), np.zeros((nc, nc))
    hit = np.zeros(len(gcls), bool)
    for j, g in enumerate(m):
        if g < 0:
            fp[pcls[j]] += 1
            continue
        cm[gcls[g], pcls[j]] += 1
        if pcls[j] == gcls[g]:
            tp[pcls[j]] += 1
            hit[g] = True
        else:
            fp[pcls[j]] += 1
    for g in np.where(~hit)[0]:
        fn[gcls[g]] += 1
    matched = int((m >= 0).sum())
    det = np.array([matched, len(keep) - matched, len(gcls) - matched], float)
    return np.concatenate([tp, fp, fn, det, cm.ravel()])


def _mean(x):
    return float(np.mean(x)) if len(x) else 0.0


def _div(a, b):
    return np.divide(a, b, out=np.zeros_like(np.asarray(a, float)), where=np.asarray(b) > 0)


def summarize(vec, nc):
    tp, fp, fn = vec[:nc], vec[nc:2 * nc], vec[2 * nc:3 * nc]
    dm, dfp, dfn = vec[3 * nc:3 * nc + 3]
    cm = vec[3 * nc + 3:].reshape(nc, nc)
    sup = tp + fn
    prec, rec = _div(tp, tp + fp), _div(tp, sup)
    f1 = _div(2 * prec * rec, prec + rec)
    m = sup > 0
    crow, ccol, diag = cm.sum(1), cm.sum(0), np.diag(cm)
    crec, cprec = _div(diag, crow), _div(diag, ccol)
    cf1 = _div(2 * cprec * crec, cprec + crec)
    cm_ok = crow > 0
    dp, dr = float(_div(dm, dm + dfp)), float(_div(dm, dm + dfn))
    return {
        "det_precision": dp, "det_recall": dr, "det_f1": float(_div(2 * dp * dr, dp + dr)),
        "cls_acc": float(_div(diag.sum(), cm.sum())) if cm.sum() > 0 else 0.0, "cls_bal_acc": _mean(crec[cm_ok]),
        "cls_macro_f1": _mean(cf1[cm_ok]),
        "e2e_acc": float(tp.sum() / sup.sum()), "e2e_bal_acc": _mean(rec[m]),
        "e2e_macro_f1": _mean(f1[m]), "e2e_weighted_f1": float((f1 * sup).sum() / sup.sum()),
        "_prec": prec, "_rec": rec, "_f1": f1, "_sup": sup,
    }


def choose_tau(images, grid, nc, thr, score_key="score"):
    best, best_tau = -1.0, grid[0]
    for tau in grid:
        f = summarize(sum(counts_at(im, tau, nc, thr, score_key=score_key) for im in images), nc)["e2e_macro_f1"]
        if f > best:
            best, best_tau = f, float(tau)
    return best_tau, best


POINT_METRICS = ["det_precision", "det_recall", "det_f1", "cls_acc", "cls_bal_acc", "cls_macro_f1",
                 "e2e_acc", "e2e_bal_acc", "e2e_macro_f1", "e2e_weighted_f1"]


def bootstrap(cnt_a, cnt_b, nc, nboot, seed):
    rng = np.random.default_rng(seed)
    n = cnt_a.shape[0]
    a = {k: [] for k in POINT_METRICS}
    b = {k: [] for k in POINT_METRICS}
    for _ in range(nboot):
        idx = rng.integers(0, n, n)
        sa, sb = summarize(cnt_a[idx].sum(0), nc), summarize(cnt_b[idx].sum(0), nc)
        for k in POINT_METRICS:
            a[k].append(sa[k])
            b[k].append(sb[k])
    out = {}
    for k in POINT_METRICS:
        xa, xb = np.array(a[k]), np.array(b[k])
        d = xa - xb
        out[k] = {"a": np.percentile(xa, [2.5, 97.5]), "b": np.percentile(xb, [2.5, 97.5]),
                  "d": np.percentile(d, [2.5, 97.5]), "p_a_gt_b": float((d > 0).mean())}
    return out


# ----------------------------------------------------------------------------- program utama
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--reuse", action="store_true", help="pakai prediksi tersimpan, tanpa menjalankan model")
    args = ap.parse_args()

    import torch

    cfg = yaml.safe_load(open(args.config))
    name = cfg["name"]
    folds = args.folds if args.folds else list(range(cfg["n_folds"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    thr = cfg.get("iou_match", 0.5)
    grid = np.arange(0.05, 0.951, 0.05)
    cache_dir = ROOT / "runs" / "compare" / name
    res_dir = ROOT / "results" / "compare"
    cache_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    ynames = yaml.safe_load(open(ROOT / cfg["folds_dir"] / f"fold_{folds[0]}" / "data.yaml"))["names"]
    names = [ynames[i] for i in sorted(ynames)] if isinstance(ynames, dict) else list(ynames)
    nc = len(names)

    perfold, counts = [], {a: [] for a in ARCHS}
    ap_cls = {a: [] for a in ARCHS}
    ap_agn = {a: [] for a in ARCHS}
    taus = {a: {} for a in ARCHS}

    for k in folds:
        fold_dir = ROOT / cfg["folds_dir"] / f"fold_{k}"
        cache = cache_dir / f"fold_{k}.pkl"
        if args.reuse and cache.exists():
            data = pickle.load(open(cache, "rb"))
            print(f"[fold {k}] memakai prediksi tersimpan")
        else:
            val_p, test_p = read_list(fold_dir / "val.txt"), read_list(fold_dir / "test.txt")
            s1 = ROOT / cfg["stage1_run"] / f"fold_{k}" / "weights" / "best.pt"
            s2 = ROOT / cfg["stage2_run"] / f"fold_{k}" / "best.pt"
            ss = ROOT / cfg["single_run"] / f"fold_{k}" / "weights" / "best.pt"
            for p in (s1, s2, ss):
                if not p.exists():
                    sys.exit(f"Tidak ada {p}")
            print(f"[fold {k}] prediksi two-stage (valid {len(val_p)}, test {len(test_p)} gambar)...")
            clf = Stage2Clf(s2, dev, tta=bool(cfg.get("s2_tta", False)))
            data = {"two_stage": {"val": run_detector(s1, val_p, cfg, "stage1", clf, dev),
                                  "test": run_detector(s1, test_p, cfg, "stage1", clf, dev)}}
            print(f"[fold {k}] prediksi single-stage...")
            data["single_stage"] = {"val": run_detector(ss, val_p, cfg, "single", None, dev),
                                    "test": run_detector(ss, test_p, cfg, "single", None, dev)}
            pickle.dump(data, open(cache, "wb"))

        score_key = "conf" if cfg.get("decouple_score", False) else "score"
        for a in ARCHS:
            val, test = data[a]["val"], data[a]["test"]
            tau, vf1 = choose_tau(val, grid, nc, thr, score_key=score_key)
            taus[a][k] = tau
            cnt = np.stack([counts_at(im, tau, nc, thr, score_key=score_key) for im in test])
            counts[a].append(cnt)
            apc = ap_from(*collect_ap(test, nc))
            apg = ap_from(*collect_ap(test, 1, agnostic=True))
            ap_cls[a].append(apc)
            ap_agn[a].append(apg)
            s = summarize(cnt.sum(0), nc)
            perfold.append({"fold": k, "arsitektur": a, "tau": round(tau, 2), "val_e2e_macro_f1": round(vf1, 4),
                            "mAP50": round(float(np.nanmean(apc[:, 0])), 4),
                            "mAP50-95": round(float(np.nanmean(apc)), 4),
                            "AP50_agnostik": round(float(apg[0, 0]), 4), "AP50-95_agnostik": round(float(apg[0].mean()), 4),
                            **{m: round(s[m], 4) for m in POINT_METRICS}})
            print(f"[fold {k}] {a:<13} tau={tau:.2f} mAP50={perfold[-1]['mAP50']} "
                  f"e2e_macroF1={perfold[-1]['e2e_macro_f1']} det_F1={perfold[-1]['det_f1']}")

    # --- gabungan seluruh fold
    cnt_all = {a: np.concatenate(counts[a]) for a in ARCHS}
    pooled = {a: summarize(cnt_all[a].sum(0), nc) for a in ARCHS}
    boot = bootstrap(cnt_all["two_stage"], cnt_all["single_stage"], nc, cfg.get("bootstrap", 1000), cfg.get("seed", 0))

    def ap_stat(lst, fn):
        v = np.array([fn(x) for x in lst])
        return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0

    ap_defs = {
        f"mAP50 ({nc} kelas)": (ap_cls, lambda x: np.nanmean(x[:, 0])),
        f"mAP50-95 ({nc} kelas)": (ap_cls, lambda x: np.nanmean(x)),
        "AP50 agnostik kelas": (ap_agn, lambda x: x[0, 0]),
        "AP50-95 agnostik kelas": (ap_agn, lambda x: x[0].mean()),
    }
    rows = []
    for label, (store, fn) in ap_defs.items():
        m2, s2_ = ap_stat(store["two_stage"], fn)
        m1, s1_ = ap_stat(store["single_stage"], fn)
        rows.append([label, f"{m2:.4f}", f"{m1:.4f}", f"{m2 - m1:+.4f}", f"+-{s2_:.4f} (antar fold)", f"+-{s1_:.4f} (antar fold)", "", ""])
    for mname in POINT_METRICS:
        b = boot[mname]
        rows.append([mname, f"{pooled['two_stage'][mname]:.4f}", f"{pooled['single_stage'][mname]:.4f}",
                     f"{pooled['two_stage'][mname] - pooled['single_stage'][mname]:+.4f}",
                     f"[{b['a'][0]:.4f}, {b['a'][1]:.4f}]", f"[{b['b'][0]:.4f}, {b['b'][1]:.4f}]",
                     f"[{b['d'][0]:+.4f}, {b['d'][1]:+.4f}]", f"{b['p_a_gt_b']:.3f}"])
    header = ["metrik", "two_stage", "single_stage", "selisih (two - single)", "CI/std two_stage",
              "CI/std single_stage", "CI selisih 95%", "P(two > single)"]
    with open(res_dir / f"{name}_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)

    sup = pooled["two_stage"]["_sup"]
    with open(res_dir / f"{name}_perclass.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["kelas", "support"] + [f"{a}_{m}" for a in ARCHS for m in ("AP50", "AP50-95", "P", "R", "F1")])
        for c, nm in enumerate(names):
            row = [nm, int(sup[c])]
            for a in ARCHS:
                aps = np.array([x[c] for x in ap_cls[a]])
                row += [round(float(np.nanmean(aps[:, 0])), 4) if not np.all(np.isnan(aps[:, 0])) else "",
                        round(float(np.nanmean(aps)), 4) if not np.all(np.isnan(aps)) else "",
                        round(float(pooled[a]["_prec"][c]), 4), round(float(pooled[a]["_rec"][c]), 4),
                        round(float(pooled[a]["_f1"][c]), 4)]
            w.writerow(row)

    with open(res_dir / f"{name}_perfold.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(perfold[0]))
        w.writeheader()
        w.writerows(perfold)

    info = {"time": datetime.now().isoformat(timespec="seconds"), "config": cfg, "git": git_info(),
            "python": platform.python_version(), "torch": torch.__version__, "folds": folds,
            "tau": {a: {str(k): v for k, v in taus[a].items()} for a in ARCHS}}
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except Exception:
        pass
    (res_dir / f"{name}_info.json").write_text(json.dumps(info, indent=2))

    # --- tampilan ringkas
    print(f"\n{'metrik':<26}{'two_stage':>11}{'single':>10}{'selisih':>10}   CI selisih 95%      P(two>single)")
    for r in rows:
        print(f"{r[0]:<26}{r[1]:>11}{r[2]:>10}{r[3]:>10}   {r[6]:<18}  {r[7]}")
    print(f"\nHasil: {res_dir / (name + '_summary.csv')}")


if __name__ == "__main__":
    main()
