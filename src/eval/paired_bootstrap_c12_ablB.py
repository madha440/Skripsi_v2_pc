"""CI bootstrap BERPASANGAN Ablation B (12 kelas), seed 0 dan seed 1: B1, B2, B3, B4 terhadap pembanding masing-masing.

    python -I src/eval/paired_bootstrap_c12_ablB.py              # hitung, verifikasi, tulis ringkasan
    python -I src/eval/paired_bootstrap_c12_ablB.py --selftest   # uji logika dengan cache c12 yang SUDAH ada (lewati yang belum), tanpa menulis

Memakai ulang fungsi paired_bootstrap_c12.py (tidak ada salinan logika). Resampel gambar test identik (1000x, seed 0) untuk semua
sistem dan seed. Skor rata-rata 2 seed per resampel = rata-rata e2e macro-F1 seed 0 dan seed 1 pada resampel yang sama.
CI menangkap variasi gambar test, bukan variasi seed training; variasi seed dilihat dari delta per seed.
Verifikasi: CI tiap sistem harus sama (4 desimal) dengan results/compare/<nama>_summary.csv, kalau tidak, tidak ada yang ditulis.

Keluaran: results/compare/paired_bootstrap_c12_ablB_summary.csv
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

# sistem -> (nama compare per seed, arsitektur)
SYS = {"two_base": ("compare_c12_{s}", "two_stage"), "single_base": ("compare_c12_{s}", "single_stage"),
       "B1": ("compare_c12_B1_{s}", "single_stage"), "B2": ("compare_c12_B2_{s}", "single_stage"),
       "B3": ("compare_c12_B3_{s}", "two_stage"), "B4": ("compare_c12_B4_{s}", "two_stage")}
PAIRS = [("B1 single-stage scale off - single-stage baseline", "B1", "single_base"),
         ("B2 single-stage HSV off - single-stage baseline", "B2", "single_base"),
         ("B3 two-stage ColorJitter off - two-stage baseline", "B3", "two_base"),
         ("B4 two-stage jitter box off - two-stage baseline", "B4", "two_base")]
SEEDS = ("s0", "s1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    F = pb.load_funcs()
    systems, data = {}, {}
    for sk, (tmpl, arch) in SYS.items():
        for s in SEEDS:
            cname = tmpl.format(s=s)
            exists = all((ROOT / "runs" / "compare" / cname / f"fold_{k}.pkl").exists() for k in range(5)) and \
                (ROOT / "results" / "compare" / f"{cname}_summary.csv").exists()
            if not exists:
                if a.selftest:
                    print(f"lewati (belum ada): {cname}")
                    continue
                sys.exit(f"BERHENTI: cache atau summary {cname} tidak ada")
            if cname not in data:
                data[cname] = pb.load_cache(cname)[1]
            systems[f"{sk}_{s}"] = (cname, arch)
    nc = pb.n_classes(list(data.values()))
    print(f"jumlah kelas dari cache: {nc}")
    cnt, nm = {}, {}
    for key, (cname, arch) in systems.items():
        cnt[key], nm[key] = pb.counts(F, data[cname], arch, nc)
    ref = next(iter(nm.values()))
    assert all(v == ref for v in nm.values()), "urutan gambar test berbeda antar sistem"
    n = len(ref)
    rng = np.random.default_rng(pb.SEED)
    idxs = [rng.integers(0, n, n) for _ in range(pb.NBOOT)]
    print(f"n gambar test gabungan: {n}; resampel {pb.NBOOT}; seed {pb.SEED}; urutan gambar identik: ya")
    boots = {k: np.array([F["summarize"](c[i].sum(0), nc)["e2e_macro_f1"] for i in idxs]) for k, c in cnt.items()}
    point = {k: F["summarize"](c.sum(0), nc)["e2e_macro_f1"] for k, c in cnt.items()}

    print("\nVERIFIKASI CI per sistem vs results/compare/<nama>_summary.csv (e2e macro-F1)")
    ok_all = True
    for key, (cname, arch) in systems.items():
        lo, hi = np.percentile(boots[key], [2.5, 97.5])
        fp, flo, fhi = pb.parse_ci(ROOT / "results" / "compare" / f"{cname}_summary.csv", pb.COL[arch])
        ok = round(point[key], 4) == fp and round(lo, 4) == flo and round(hi, 4) == fhi
        ok_all &= ok
        print(f"{key:<14}{cname:<20}{point[key]:.4f} [{lo:.4f}, {hi:.4f}]  file: {fp:.4f} [{flo:.4f}, {fhi:.4f}]  {'cocok' if ok else 'TIDAK COCOK'}")
    if not ok_all:
        sys.exit("\nBERHENTI: CI tidak cocok, tidak ada ringkasan ditulis.")
    print("\nSemua CI per sistem cocok sampai 4 desimal.\n")

    head = ["pasangan", "delta_s0", "delta_s1", "delta_rata2_2seed", "ci95_bawah_rata2", "ci95_atas_rata2", "CI_memuat_nol", "tanda_sama_di_2_seed"]
    rows = []
    for label, ka, kb in PAIRS:
        have = [s for s in SEEDS if f"{ka}_{s}" in systems and f"{kb}_{s}" in systems]
        if not have:
            continue
        pt = {s: point[f"{ka}_{s}"] - point[f"{kb}_{s}"] for s in have}
        bt = {s: boots[f"{ka}_{s}"] - boots[f"{kb}_{s}"] for s in have}
        d_avg = sum(bt.values()) / len(have)
        lo, hi = np.percentile(d_avg, [2.5, 97.5])
        mean_pt = sum(pt.values()) / len(have)
        d = lambda s: f"{pt[s]:+.4f}" if s in pt else "-"
        rows.append([label + ("" if len(have) == 2 else f" (hanya {have[0]})"), d("s0"), d("s1"), f"{mean_pt:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                     "ya" if lo <= 0 <= hi else "tidak",
                     ("ya" if pt["s0"] * pt["s1"] > 0 else "tidak") if len(have) == 2 else "-"])
    for r in rows:
        print(f"{r[0]:<62} s0 {r[1]}  s1 {r[2]}  rata2 {r[3]}  CI [{r[4]}, {r[5]}]  memuat nol: {r[6]}  tanda sama: {r[7]}")
    if a.selftest:
        print("\nSELFTEST selesai. Tidak ada file ditulis.")
        return
    out = ROOT / "results" / "compare" / "paired_bootstrap_c12_ablB_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
    print(f"\nDitulis {out}")


if __name__ == "__main__":
    main()
