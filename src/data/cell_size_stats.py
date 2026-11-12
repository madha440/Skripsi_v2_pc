"""Ukur ukuran sel per kelas (dalam piksel) untuk memilih jendela crop Stage 2.

Pemakaian (dari root proyek):
    python src/data/cell_size_stats.py data/chula_v8 [--imgsz 640]

Label polygon bernilai ternormalisasi terhadap gambar yang sudah di-Fit ke imgsz x imgsz,
jadi ukuran piksel = nilai x imgsz. "Diameter" = akar dari luas bounding box (sqrt(w*h)).
"""
import argparse
import glob
import os

import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--imgsz", type=int, default=640)
args = ap.parse_args()

cfg = yaml.safe_load(open(os.path.join(args.root, "data.yaml")))
names = cfg["names"]
names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)

diam = {i: [] for i in range(len(names))}
w_all, h_all = [], []
n_edge = n_total = 0
eps = 1.5 / args.imgsz  # sel dianggap menyentuh tepi jika bbox <= 1,5 px dari batas

for s in ("train", "valid", "test"):
    for f in glob.glob(os.path.join(args.root, s, "labels", "*.txt")):
        for ln in open(f):
            p = ln.split()
            if len(p) < 7:
                continue
            c = int(p[0])
            xs = np.array(p[1::2], dtype=float)
            ys = np.array(p[2::2], dtype=float)
            w = (xs.max() - xs.min()) * args.imgsz
            h = (ys.max() - ys.min()) * args.imgsz
            diam[c].append(np.sqrt(w * h))
            w_all.append(w)
            h_all.append(h)
            n_total += 1
            if xs.min() <= eps or ys.min() <= eps or xs.max() >= 1 - eps or ys.max() >= 1 - eps:
                n_edge += 1

print(f"imgsz = {args.imgsz}px, total sel = {n_total}")
print(f"Sel menyentuh tepi gambar: {n_edge} ({100 * n_edge / n_total:.1f}%)")
print(f"Lebar bbox  : median {np.median(w_all):.0f}px, p95 {np.percentile(w_all, 95):.0f}px, maks {max(w_all):.0f}px")
print(f"Tinggi bbox : median {np.median(h_all):.0f}px, p95 {np.percentile(h_all, 95):.0f}px, maks {max(h_all):.0f}px")
print()
print(f"{'kelas':<16}{'n':>7}{'p10':>7}{'median':>8}{'p90':>7}{'maks':>7}   (diameter setara, px)")
for c, name in enumerate(names):
    d = np.array(diam[c])
    if len(d) == 0:
        continue
    print(f"{name:<16}{len(d):>7}{np.percentile(d, 10):>7.0f}{np.median(d):>8.0f}{np.percentile(d, 90):>7.0f}{d.max():>7.0f}")
