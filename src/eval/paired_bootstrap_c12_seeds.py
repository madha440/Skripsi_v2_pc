"""CI bootstrap BERPASANGAN dua seed (0 dan 1) untuk selisih e2e macro-F1, 12 kelas (c12).

    python -I src/eval/paired_bootstrap_c12_seeds.py              # hitung dan tulis ringkasan
    python -I src/eval/paired_bootstrap_c12_seeds.py --selftest   # uji logika dengan cache 13 kelas lama compare_s0 + compare_s1 (tanpa menulis)

Seed di sini = seed training Stage 2 dan single-stage. Stage 1 hanya seed 0 (dipakai bersama di semua compare).
Fungsi (pencocokan, tau, cache, verifikasi) dipakai ulang dari paired_bootstrap_c12.py, tidak ada salinan logika.
Resampel gambar test (1000x, seed 0) IDENTIK untuk semua sistem dan kedua seed. Skor "rata-rata 2 seed" per resampel =
rata-rata e2e macro-F1 seed 0 dan seed 1 pada resampel yang sama. Catatan: CI ini menangkap variasi gambar test, bukan variasi
antar-seed; variasi antar-seed dilihat dari selisih per seed (kolom delta_s0, delta_s1) dan rentangnya.
Verifikasi: CI per sistem harus sama (4 desimal) dengan results/compare/<nama>_summary.csv, kalau tidak, tidak ada yang ditulis.

Keluaran: results/compare/paired_bootstrap_c12_seeds_summary.csv
"""
import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("pb12", ROOT / "src" / "eval" / "paired_bootstrap_c12.py")
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)

COMPARES = {"base_s0": "compare_c12_s0", "B1_s0": "compare_c12_B1_s0", "base_s1": "compare_c12_s1", "B1_s1": "compare_c12_B1_s1"}
SYSTEMS = {"two_s0": ("base_s0", "two_stage"), "single_s0": ("base_s0", "single_stage"), "B1_s0": ("B1_s0", "single_stage"),
           "two_s1": ("base_s1", "two_stage"), "single_s1": ("base_s1", "single_stage"), "B1_s1": ("B1_s1", "single_stage")}
PAIRS = [("a. Two-stage baseline - Single-stage baseline", "two", "single"),
         ("b. Single-stage B1 (scale off) - Single-stage baseline", "B1", "single"),
         ("c. Two-stage baseline - Single-stage B1 (scale off)", "two", "B1")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    F = pb.load_funcs()
    if a.selftest:
        compares = {"base_s0": "compare_s0", "base_s1": "compare_s1"}
        systems = {"two_s0": ("base_s0", "two_stage"), "single_s0": ("base_s0", "single_stage"),
                   "two_s1": ("base_s1", "two_stage"), "single_s1": ("base_s1", "single_stage")}
        pairs = [PAIRS[0]]
    else:
        compares, systems, pairs = COMPARES, SYSTEMS, PAIRS
    data = {k: pb.load_cache(v)[1] for k, v in compares.items()}
    nc = pb.n_classes(list(data.values()))
    print(f"jumlah kelas dari cache: {nc}")

    cnt, nm = {}, {}
    for sk, (ck, arch) in systems.items():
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
    for sk, (ck, arch) in systems.items():
        cname = compares[ck]
        lo, hi = np.percentile(boots[sk], [2.5, 97.5])
        fp, flo, fhi = pb.parse_ci(ROOT / "results" / "compare" / f"{cname}_summary.csv", pb.COL[arch])
        ok = round(point[sk], 4) == fp and round(lo, 4) == flo and round(hi, 4) == fhi
        ok_all &= ok
        print(f"{sk:<11}{cname:<20}{point[sk]:.4f} [{lo:.4f}, {hi:.4f}]  file: {fp:.4f} [{flo:.4f}, {fhi:.4f}]  {'cocok' if ok else 'TIDAK COCOK'}")
    if not ok_all:
        sys.exit("\nBERHENTI: CI tidak cocok, tidak ada ringkasan ditulis.")
    print("\nSemua CI per sistem cocok sampai 4 desimal.")

    rows = []
    for label, ka, kb in pairs:
        pt, bt = {}, {}
        for s in ("s0", "s1"):
            pt[s] = point[f"{ka}_{s}"] - point[f"{kb}_{s}"]
            bt[s] = boots[f"{ka}_{s}"] - boots[f"{kb}_{s}"]
        d_avg = (bt["s0"] + bt["s1"]) / 2
        lo, hi = np.percentile(d_avg, [2.5, 97.5])
        mean_pt = (pt["s0"] + pt["s1"]) / 2
        rows.append([label, f"{pt['s0']:+.4f}", f"{pt['s1']:+.4f}", f"{mean_pt:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                     "ya" if lo <= 0 <= hi else "tidak", "ya" if pt["s0"] * pt["s1"] > 0 else "tidak"])
    head = ["pasangan", "delta_s0", "delta_s1", "delta_rata2_2seed", "ci95_bawah_rata2", "ci95_atas_rata2", "CI_memuat_nol", "tanda_sama_di_2_seed"]
    for r in rows:
        print(f"{r[0]:<58} s0 {r[1]}  s1 {r[2]}  rata2 {r[3]}  CI [{r[4]}, {r[5]}]  memuat nol: {r[6]}  tanda sama: {r[7]}")
    if a.selftest:
        print("\nSELFTEST lolos. Tidak ada file ditulis.")
        return
    out = ROOT / "results" / "compare" / "paired_bootstrap_c12_seeds_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    print(f"\nDitulis {out}")


if __name__ == "__main__":
    main()
