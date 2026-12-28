"""CI bootstrap BERPASANGAN dua seed (0 dan 1) untuk ablasi 2x2 komponen MTL single-stage (12 kelas, c12).

    python -I src/eval/paired_bootstrap_c12_mtl_abl.py

Membandingkan empat konfigurasi single-stage pada basis c12 standar:
  - plain     : YOLO11n-seg polos (cls_head=false, weighted_loss=false)
  - headonly  : + blok residual Conv 3x3 saja (cls_head=true, weighted_loss=false)
  - wlossonly : + BCE berbobot saja (cls_head=false, weighted_loss=true)
  - mtl       : keduanya aktif (single-stage MTL dasar di Tabel 2)

Memakai ulang fungsi paired_bootstrap_c12.py tanpa salinan logika. Resampel gambar test (1000x, seed 0)
IDENTIK untuk semua sistem dan kedua seed. Verifikasi: CI tiap sistem harus sama (4 desimal) dengan
results/compare/<nama>_summary.csv sebelum menulis keluaran.

Keluaran: results/compare/paired_bootstrap_c12_mtl_abl_summary.csv
"""
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("pb12", ROOT / "src" / "eval" / "paired_bootstrap_c12.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)

COMPARES = {
    "plain_s0": "compare_c12_plain_s0",
    "head_s0": "compare_c12_headonly_s0",
    "wloss_s0": "compare_c12_wlossonly_s0",
    "mtl_s0": "compare_c12_s0",
    "plain_s1": "compare_c12_plain_s1",
    "head_s1": "compare_c12_headonly_s1",
    "wloss_s1": "compare_c12_wlossonly_s1",
    "mtl_s1": "compare_c12_s1",
}
SYSTEMS = {
    "plain_s0": ("plain_s0", "single_stage"),
    "head_s0": ("head_s0", "single_stage"),
    "wloss_s0": ("wloss_s0", "single_stage"),
    "mtl_s0": ("mtl_s0", "single_stage"),
    "two_s0": ("mtl_s0", "two_stage"),
    "plain_s1": ("plain_s1", "single_stage"),
    "head_s1": ("head_s1", "single_stage"),
    "wloss_s1": ("wloss_s1", "single_stage"),
    "mtl_s1": ("mtl_s1", "single_stage"),
    "two_s1": ("mtl_s1", "two_stage"),
}
PAIRS = [
    ("a. +Blok residual saja (A1) - YOLO11n-seg polos (A0)", "head", "plain"),
    ("b. +BCE berbobot saja (A2) - YOLO11n-seg polos (A0)", "wloss", "plain"),
    ("c. Single-stage MTL penuh (A3) - YOLO11n-seg polos (A0)", "mtl", "plain"),
    ("d. Single-stage MTL penuh (A3) - +Blok residual saja (A1)", "mtl", "head"),
    ("e. Single-stage MTL penuh (A3) - +BCE berbobot saja (A2)", "mtl", "wloss"),
    ("f. Two-stage baseline - YOLO11n-seg polos (A0)", "two", "plain"),
]


def main():
    F = pb.load_funcs()
    for ck, cname in COMPARES.items():
        ok_cache = all((ROOT / "runs" / "compare" / cname / f"fold_{k}.pkl").exists() for k in range(5))
        ok_sum = (ROOT / "results" / "compare" / f"{cname}_summary.csv").exists()
        if not (ok_cache and ok_sum):
            sys.exit(f"BERHENTI: cache atau summary {cname} belum lengkap")

    data = {k: pb.load_cache(v)[1] for k, v in COMPARES.items()}
    nc = pb.n_classes(list(data.values()))
    print(f"jumlah kelas dari cache: {nc}")

    cnt, nm = {}, {}
    for sk, (ck, arch) in SYSTEMS.items():
        cnt[sk], nm[sk] = pb.counts(F, data[ck], arch, nc)
    ref = next(iter(nm.values()))
    assert all(v == ref for v in nm.values()), "urutan gambar test berbeda antar sistem/seed"
    n = len(ref)
    rng = np.random.default_rng(pb.SEED)
    idxs = [rng.integers(0, n, n) for _ in range(pb.NBOOT)]
    print(f"n gambar test gabungan: {n}; resampel {pb.NBOOT}; seed {pb.SEED}; urutan gambar identik: ya")

    boots = {k: np.array([F["summarize"](c[i].sum(0), nc)["e2e_macro_f1"] for i in idxs]) for k, c in cnt.items()}
    point = {k: F["summarize"](c.sum(0), nc)["e2e_macro_f1"] for k, c in cnt.items()}

    print("\nVERIFIKASI CI per sistem vs results/compare/<nama>_summary.csv (e2e macro-F1)")
    ok_all = True
    for sk, (ck, arch) in SYSTEMS.items():
        cname = COMPARES[ck]
        lo, hi = np.percentile(boots[sk], [2.5, 97.5])
        fp, flo, fhi = pb.parse_ci(ROOT / "results" / "compare" / f"{cname}_summary.csv", pb.COL[arch])
        ok = round(point[sk], 4) == fp and round(lo, 4) == flo and round(hi, 4) == fhi
        ok_all &= ok
        print(f"{sk:<11}{cname:<26}{point[sk]:.4f} [{lo:.4f}, {hi:.4f}]  file: {fp:.4f} [{flo:.4f}, {fhi:.4f}]  {'cocok' if ok else 'TIDAK COCOK'}")
    if not ok_all:
        sys.exit("\nBERHENTI: CI tidak cocok, tidak ada ringkasan ditulis.")
    print("\nSemua CI per sistem cocok sampai 4 desimal.\n")

    print("RINGKASAN POIN PER SISTEM (e2e macro-F1):")
    for k, label in [("plain", "A0 polos"), ("head", "A1 +residual"), ("wloss", "A2 +BCE"), ("mtl", "A3 MTL penuh"), ("two", "Two-stage")]:
        p0, p1 = point[f"{k}_s0"], point[f"{k}_s1"]
        print(f"  {label:<16} s0={p0:.4f}  s1={p1:.4f}  rata2={(p0+p1)/2:.4f}")
    print()

    head = ["pasangan", "delta_s0", "delta_s1", "delta_rata2_2seed", "ci95_bawah_rata2", "ci95_atas_rata2", "CI_memuat_nol", "tanda_sama_di_2_seed"]
    rows = []
    for label, ka, kb in PAIRS:
        pt = {s: point[f"{ka}_{s}"] - point[f"{kb}_{s}"] for s in ("s0", "s1")}
        bt = {s: boots[f"{ka}_{s}"] - boots[f"{kb}_{s}"] for s in ("s0", "s1")}
        d_avg = (bt["s0"] + bt["s1"]) / 2
        lo, hi = np.percentile(d_avg, [2.5, 97.5])
        mean_pt = (pt["s0"] + pt["s1"]) / 2
        rows.append([
            label,
            f"{pt['s0']:+.4f}",
            f"{pt['s1']:+.4f}",
            f"{mean_pt:+.4f}",
            f"{lo:+.4f}",
            f"{hi:+.4f}",
            "ya" if lo <= 0 <= hi else "tidak",
            "ya" if pt["s0"] * pt["s1"] > 0 else "tidak",
        ])
    for r in rows:
        print(f"{r[0]:<58} s0 {r[1]}  s1 {r[2]}  rata2 {r[3]}  CI [{r[4]}, {r[5]}]  memuat nol: {r[6]}  tanda sama: {r[7]}")

    out = ROOT / "results" / "compare" / "paired_bootstrap_c12_mtl_abl_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    print(f"\nDitulis {out}")


if __name__ == "__main__":
    main()
