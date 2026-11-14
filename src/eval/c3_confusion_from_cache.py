"""Analisis C3: confusion matrix end-to-end dari cache prediksi evaluasi gabungan (tanpa GPU, tanpa training).

Memakai cache runs/compare/<name>/fold_k.pkl (prediksi + GT per gambar, dibuat compare_architectures.py)
sehingga TIDAK membaca label dataset: aman walau label sudah diubah ke 12 kelas.
Fungsi pencocokan (greedy_match, counts_at, summarize, choose_tau) diambil langsung dari
compare_architectures.py lewat AST, jadi logikanya identik dengan evaluasi resmi dan tidak butuh torch.

    python -I src/eval/c3_confusion_from_cache.py --name compare_s0
    python -I src/eval/c3_confusion_from_cache.py --name compare_s1

Keluaran di results/compare/:
    <name>_c3_<arsitektur>_confusion_jumlah.csv    baris = kelas GT, kolom = kelas prediksi + kolom "tak_terdeteksi"
    <name>_c3_<arsitektur>_confusion_pct_baris.csv sama, dalam persen per baris GT
    <name>_c3_<arsitektur>_pasangan_tertukar.csv   pasangan (GT -> prediksi) terurut jumlah, hanya yang salah kelas
    <name>_c3_<arsitektur>_f1_per_kelas.csv        P/R/F1 end-to-end per kelas (untuk dicocokkan dengan <name>_perclass.csv)
"""
import argparse
import ast
import csv
import pickle
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
NEED = {"greedy_match", "_mean", "_div", "counts_at", "summarize", "choose_tau"}


def load_funcs():
    src = (ROOT / "src" / "eval" / "compare_architectures.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NEED]
    assert {n.name for n in body} == NEED, "fungsi yang dibutuhkan tidak lengkap"
    ns = {"np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), "compare_architectures(subset)", "exec"), ns)
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="mis. compare_s0")
    ap.add_argument("--archs", nargs="*", default=["single_stage", "two_stage"])
    a = ap.parse_args()
    F = load_funcs()
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{a.name}.yaml"))
    thr = cfg.get("iou_match", 0.5)
    grid = np.arange(0.05, 0.951, 0.05)
    names = yaml.safe_load(open(ROOT / cfg["folds_dir"] / "fold_0" / "data.yaml"))["names"]
    # Cache lama dibuat dari model 13 kelas. Jangan percaya yaml yang sudah 12 kelas.
    n_cache = None
    caches = []
    for k in range(cfg["n_folds"]):
        d = pickle.load(open(ROOT / "runs" / "compare" / a.name / f"fold_{k}.pkl", "rb"))
        caches.append(d)
        for arch in a.archs:
            for sp in ("val", "test"):
                for im in d[arch][sp]:
                    m = max(int(im["cls"].max()) if len(im["cls"]) else -1, int(im["gt_cls"].max()) if len(im["gt_cls"]) else -1)
                    n_cache = m if n_cache is None else max(n_cache, m)
    nc = n_cache + 1
    if len(names) != nc:
        # data.yaml sekarang 12 kelas, cache 13 kelas: pakai daftar 13 kelas lama dari cadangan
        old = yaml.safe_load(open(ROOT / "data" / "chula_v8" / "_uncategorized_backup" / "data.yaml"))["names"]
        names = list(old)
    assert len(names) == nc, f"jumlah nama {len(names)} != kelas di cache {nc}"
    print(f"Cache: {nc} kelas, iou_match={thr}")

    out = ROOT / "results" / "compare"
    for arch in a.archs:
        cm_all = np.zeros((nc, nc))
        gt_all = np.zeros(nc)
        tp = np.zeros(nc); fp = np.zeros(nc); fn = np.zeros(nc)
        taus = []
        for k, d in enumerate(caches):
            tau, _ = F["choose_tau"](d[arch]["val"], grid, nc, thr)
            taus.append(tau)
            vec = sum(F["counts_at"](im, tau, nc, thr) for im in d[arch]["test"])
            tp += vec[:nc]; fp += vec[nc:2 * nc]; fn += vec[2 * nc:3 * nc]
            cm_all += vec[3 * nc + 3:].reshape(nc, nc)
            for im in d[arch]["test"]:
                gt_all += np.bincount(im["gt_cls"], minlength=nc)
        matched = cm_all.sum(1)
        miss = gt_all - matched
        counts = np.hstack([cm_all, miss[:, None]])
        pct = counts / np.maximum(counts.sum(1, keepdims=True), 1) * 100
        cols = list(names) + ["tak_terdeteksi"]
        stem = out / f"{a.name}_c3_{arch}"
        for suffix, M, fmt in (("confusion_jumlah", counts, "{:.0f}"), ("confusion_pct_baris", pct, "{:.1f}")):
            with open(f"{stem}_{suffix}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["GT\\prediksi"] + cols + ["jumlah_GT"])
                for i, nm in enumerate(names):
                    w.writerow([nm] + [fmt.format(x) for x in M[i]] + [f"{gt_all[i]:.0f}"])
        pairs = [(names[i], cols[j], counts[i, j], pct[i, j]) for i in range(nc) for j in range(nc + 1) if i != j and counts[i, j] > 0]
        pairs.sort(key=lambda t: -t[2])
        with open(f"{stem}_pasangan_tertukar.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["GT", "diprediksi_sebagai", "jumlah", "persen_dari_GT"])
            for gname, p, c, pc in pairs:
                w.writerow([gname, p, f"{c:.0f}", f"{pc:.1f}"])
        prec = np.divide(tp, tp + fp, out=np.zeros(nc), where=(tp + fp) > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros(nc), where=(tp + fn) > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(nc), where=(prec + rec) > 0)
        with open(f"{stem}_f1_per_kelas.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["kelas", "support", "P", "R", "F1"])
            for i, nm in enumerate(names):
                w.writerow([nm, f"{tp[i] + fn[i]:.0f}", f"{prec[i]:.4f}", f"{rec[i]:.4f}", f"{f1[i]:.4f}"])
        print(f"[{arch}] tau per fold: {[round(t, 2) for t in taus]}  -> {stem}_*.csv")
        mi = names.index("Macrocyte")
        print(f"[{arch}] Macrocyte: GT {gt_all[mi]:.0f}, F1 {f1[mi]:.4f}, R {rec[mi]:.4f}, P {prec[mi]:.4f}")
        print(f"[{arch}] 8 pasangan tertukar teratas: " + "; ".join(f"{g}->{p} {c:.0f}" for g, p, c, _ in pairs[:8]))


if __name__ == "__main__":
    main()
