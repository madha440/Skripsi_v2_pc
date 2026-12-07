"""Bandingkan prediksi engine (dari e2e_bench.py) dengan prediksi PyTorch (cache compare_architectures), fold 0.

Jalankan di PC dari ROOT proyek, setelah results/e2e/<tag>/ ditarik dari Jetson ke results/jetson_e2e/<tag>/:
    python jetson/eval_jetson_preds.py --dir results/jetson_e2e/fp16

Keluaran:
  - metrik titik operasi (tau fold 0) untuk PyTorch dan engine, dan selisihnya
  - kesepakatan per sel GT: persentase sel GT yang kelas prediksinya (atau "tidak terdeteksi") sama
  - uji Wilcoxon latensi end-to-end per gambar two-stage vs single-stage (bila scipy ada)
  - <dir>/banding_pytorch.csv
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "eval"))
from compare_architectures import counts_at, greedy_match, summarize  # noqa: E402

NC, THR = 12, 0.5
KEYS = ["det_precision", "det_recall", "det_f1", "cls_acc", "cls_macro_f1", "e2e_acc", "e2e_macro_f1", "e2e_weighted_f1"]


def gt_assign(im, tau):
    """Kelas prediksi per sel GT pada tau (-1 = tidak terdeteksi), sama dengan logika counts_at."""
    keep = np.where(im["score"] >= tau)[0]
    keep = keep[np.argsort(-im["score"][keep], kind="stable")]
    m = greedy_match(im["iou"].astype(np.float32)[keep], THR)
    out = np.full(len(im["gt_cls"]), -1)
    for j, g in enumerate(m):
        if g >= 0:
            out[g] = im["cls"][keep][j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--cache", default="runs/compare/compare_c12_s0/fold_0.pkl")
    ap.add_argument("--tau-two", type=float, default=0.35)
    ap.add_argument("--tau-single", type=float, default=0.55)
    a = ap.parse_args()
    d = Path(a.dir)
    ref = pickle.load(open(ROOT / a.cache, "rb"))
    taus = {"two_stage": a.tau_two, "single_stage": a.tau_single}
    rows = []
    for arch, tau in taus.items():
        p = d / f"{arch}_preds.pkl"
        if not p.exists():
            print(f"[lewati] {p} tidak ada")
            continue
        eng = {im["name"]: im for im in pickle.load(open(p, "rb"))}
        pt = {Path(im["name"]).name: im for im in ref[arch]["test"]}
        names = sorted(set(eng) & set(pt))
        if len(names) != len(pt):
            print(f"[peringatan] {arch}: {len(names)} dari {len(pt)} gambar cocok namanya")
        s_pt = summarize(sum(counts_at(pt[n], tau, NC, THR) for n in names), NC)
        s_en = summarize(sum(counts_at(eng[n], tau, NC, THR) for n in names), NC)
        same = tot = 0
        for n in names:
            ga, gb = gt_assign(pt[n], tau), gt_assign(eng[n], tau)
            same += int((ga == gb).sum())
            tot += len(ga)
        print(f"\n== {arch} (tau {tau}, {len(names)} gambar, {tot} sel GT)")
        print(f"{'metrik':<18}{'PyTorch':>10}{'engine':>10}{'selisih':>10}")
        for k in KEYS:
            print(f"{k:<18}{s_pt[k]:>10.4f}{s_en[k]:>10.4f}{s_en[k] - s_pt[k]:>+10.4f}")
            rows.append({"arsitektur": arch, "metrik": k, "pytorch": round(s_pt[k], 4),
                         "engine": round(s_en[k], 4), "selisih": round(s_en[k] - s_pt[k], 4)})
        print(f"kesepakatan per sel GT: {same / tot:.2%} ({same}/{tot})")
        rows.append({"arsitektur": arch, "metrik": "kesepakatan_sel_GT", "pytorch": "", "engine": round(same / tot, 4),
                     "selisih": ""})
    if rows:
        with open(d / "banding_pytorch.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    lat = {}
    for arch in taus:
        p = d / f"{arch}_pergambar.csv"
        if p.exists():
            lat[arch] = {r["gambar"]: float(r["total_ms"]) for r in csv.DictReader(open(p))}
    if len(lat) == 2:
        names = sorted(set(lat["two_stage"]) & set(lat["single_stage"]))
        x = np.array([lat["two_stage"][n] for n in names])
        y = np.array([lat["single_stage"][n] for n in names])
        print(f"\nLatensi e2e per gambar (median): two-stage {np.median(x):.2f} ms, single {np.median(y):.2f} ms, "
              f"rasio median {np.median(x / y):.2f}x, two-stage lebih lambat di {(x > y).sum()}/{len(names)} gambar")
        try:
            from scipy.stats import wilcoxon
            r = wilcoxon(x, y)
            print(f"Wilcoxon signed-rank: statistik {r.statistic:.1f}, p = {r.pvalue:.2e}")
        except ImportError:
            print("scipy tidak ada, uji Wilcoxon dilewati")
    print(f"\nCSV: {d / 'banding_pytorch.csv'}")


if __name__ == "__main__":
    main()
