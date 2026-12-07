"""CI bootstrap BERPASANGAN untuk selisih e2e macro-F1 antar sistem. Jalankan dari ROOT proyek:

    python src/eval/paired_bootstrap.py

Logika identik dengan compare_architectures.py (fungsinya diimpor, bukan disalin):
  * Prediksi diambil dari cache runs/compare/<nama>/fold_k.pkl (tanpa inferensi ulang, tanpa GPU).
  * Per fold: ambang skor tau dipilih di valid fold (choose_tau), hitungan per gambar test dari counts_at.
  * Unit resampling = GAMBAR test, seluruh fold digabung (urutan fold 0..4, seperti np.concatenate di compare).
  * np.random.default_rng(seed) dengan seed config (0), idx = rng.integers(0, n, n) per resampel, 1000 resampel.
    Aliran indeks hanya bergantung pada seed dan n, jadi sama untuk semua sistem: itulah pemasangannya.
  * Untuk tiap resampel: e2e macro-F1 tiap sistem dari cnt[idx].sum(0), lalu selisih A - B; ambil persentil
    2,5 dan 97,5 serta median.
Verifikasi: CI per sistem hasil skrip ini harus sama dengan CI di results/compare/*_summary.csv.
Selisih dua seed: selisih per seed pada indeks resampel yang SAMA, lalu dirata-ratakan per resampel.
"""
import csv
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "eval"))
import compare_architectures as C  # noqa: E402

THR = 0.5
GRID = np.arange(0.05, 0.951, 0.05)
NBOOT, SEED = 1000, 0
NAMES = {"v3": "compare_s%d", "v4": "compare_mnv4_s%d", "11m": "compare_11m_s%d", "cbam": "compare_cbam_neck_s%d",
         "clsA": "compare_clsgain_a_s%d", "clsB": "compare_clsgain_b_s%d"}
# sistem = (kunci, seed) -> (nama compare, arsitektur di cache)
SYSTEMS = {"two_v3": ("v3", "two_stage"), "two_v4": ("v4", "two_stage"), "n": ("v3", "single_stage"),
           "11m": ("11m", "single_stage"), "cbam": ("cbam", "single_stage"), "clsA": ("clsA", "single_stage"),
           "clsB": ("clsB", "single_stage")}
PAIRS = [("a. Two-stage V4 - Two-stage V3", "two_v4", "two_v3"),
         ("b. Single-stage 11m - baseline n", "11m", "n"),
         ("c. cls-gain A (2x) - baseline n", "clsA", "n"),
         ("d. CBAM neck - baseline n", "cbam", "n"),
         ("e. cls-gain B (4x) - baseline n", "clsB", "n"),
         ("f. Two-stage V3 - Single-stage 11m", "two_v3", "11m")]
SEEDS = (0, 1)


def load_counts(compare_name, arch):
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{compare_name}.yaml"))
    assert cfg.get("bootstrap", 1000) == NBOOT and cfg.get("seed", 0) == SEED and cfg.get("iou_match", 0.5) == THR, compare_name
    cnts, names, nc = [], [], 13
    for k in range(cfg["n_folds"]):
        data = pickle.load(open(ROOT / "runs" / "compare" / compare_name / f"fold_{k}.pkl", "rb"))
        val, test = data[arch]["val"], data[arch]["test"]
        tau, _ = C.choose_tau(val, GRID, nc, THR)
        cnts.append(np.stack([C.counts_at(im, tau, nc, THR) for im in test]))
        names += [im["name"] for im in test]
    return np.concatenate(cnts), names


def boot_e2e(cnt, idxs, nc=13):
    return np.array([C.summarize(cnt[i].sum(0), nc)["e2e_macro_f1"] for i in idxs])


def parse_ci(path, which):
    for r in csv.DictReader(open(path, newline="")):
        if r["metrik"] == "e2e_macro_f1":
            m = re.match(r"\[([-+0-9.]+), ([-+0-9.]+)\]", r[which])
            return float(r[which.replace("CI/std ", "")]), float(m.group(1)), float(m.group(2))


def main():
    cnt, nm = {}, {}
    for s in SEEDS:
        for key, (n_, arch) in SYSTEMS.items():
            cname = NAMES[n_] % s
            if (cname, arch) not in cnt:
                cnt[(cname, arch)], nm[(cname, arch)] = load_counts(cname, arch)
    ref_names = next(iter(nm.values()))
    for k, v in nm.items():
        assert v == ref_names, f"urutan gambar test berbeda: {k}"
    n = len(ref_names)
    rng = np.random.default_rng(SEED)
    idxs = [rng.integers(0, n, n) for _ in range(NBOOT)]  # aliran sama dengan bootstrap() di compare
    print(f"n gambar test gabungan: {n}; resampel {NBOOT}; seed {SEED}; urutan gambar identik antar sistem: ya")

    boots, point = {}, {}
    for key in cnt:
        boots[key] = boot_e2e(cnt[key], idxs)
        point[key] = C.summarize(cnt[key].sum(0), 13)["e2e_macro_f1"]

    # --- verifikasi terhadap CI per sistem yang sudah ada
    print("\nVERIFIKASI CI per sistem (skrip ini vs results/compare/*_summary.csv), e2e macro-F1")
    print(f"{'sistem':<28}{'seed':>5}  {'skrip ini':<26}{'file lama':<26}cocok")
    all_ok = True
    for s in SEEDS:
        for cname_t, arch, col, label in [(NAMES["v3"], "two_stage", "CI/std two_stage", "two-stage V3"),
                                          (NAMES["v4"], "two_stage", "CI/std two_stage", "two-stage V4"),
                                          (NAMES["v3"], "single_stage", "CI/std single_stage", "single baseline n"),
                                          (NAMES["11m"], "single_stage", "CI/std single_stage", "single 11m"),
                                          (NAMES["cbam"], "single_stage", "CI/std single_stage", "single CBAM neck"),
                                          (NAMES["clsA"], "single_stage", "CI/std single_stage", "single cls-gain A"),
                                          (NAMES["clsB"], "single_stage", "CI/std single_stage", "single cls-gain B")]:
            cname = cname_t % s
            lo, hi = np.percentile(boots[(cname, arch)], [2.5, 97.5])
            pt = point[(cname, arch)]
            fp, flo, fhi = parse_ci(ROOT / "results" / "compare" / f"{cname}_summary.csv",
                                    col)
            ok = (round(pt, 4) == fp) and (round(lo, 4) == flo) and (round(hi, 4) == fhi)
            all_ok &= ok
            print(f"{label:<28}{s:>5}  {pt:.4f} [{lo:.4f}, {hi:.4f}]  {fp:.4f} [{flo:.4f}, {fhi:.4f}]  {'ya' if ok else 'TIDAK'}")
    if not all_ok:
        sys.exit("\nBERHENTI: CI per sistem tidak cocok dengan file lama; tidak ada ringkasan ditulis.")
    print("\nSemua CI per sistem cocok sampai 4 desimal.")

    # --- selisih berpasangan
    rows, deltas = [], {}
    for label, ka, kb in PAIRS:
        per_seed_boot, per_seed_pt = [], []
        for s in SEEDS:
            A = (NAMES[SYSTEMS[ka][0]] % s, SYSTEMS[ka][1])
            B = (NAMES[SYSTEMS[kb][0]] % s, SYSTEMS[kb][1])
            d = boots[A] - boots[B]
            dp = point[A] - point[B]
            per_seed_boot.append(d); per_seed_pt.append(dp)
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append([label, str(s), f"{dp:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}", "ya" if lo <= 0 <= hi else "tidak",
                         NBOOT, SEED, f"{np.median(d):+.4f}"])
        d = np.mean(per_seed_boot, axis=0)
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append([label, "rata-rata seed 0 dan 1", f"{np.mean(per_seed_pt):+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                     "ya" if lo <= 0 <= hi else "tidak", NBOOT, SEED, f"{np.median(d):+.4f}"])

    out = ROOT / "results" / "compare" / "paired_bootstrap_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pasangan", "seed", "delta", "ci95_bawah", "ci95_atas", "apakah_CI_memuat_nol", "n_resampel",
                    "seed_acak", "median_bootstrap"])
        w.writerows(rows)
    print(f"\nDitulis {out}\n")
    print(f"{'pasangan':<38}{'seed':<24}{'delta':>9}{'ci95_bawah':>12}{'ci95_atas':>11}  memuat nol  median")
    for r in rows:
        print(f"{r[0]:<38}{r[1]:<24}{r[2]:>9}{r[3]:>12}{r[4]:>11}  {r[5]:<10}  {r[8]}")


if __name__ == "__main__":
    main()
