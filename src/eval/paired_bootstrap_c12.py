"""CI bootstrap BERPASANGAN untuk selisih e2e macro-F1 antar sistem 12 kelas (c12), seed 0.

    python -I src/eval/paired_bootstrap_c12.py              # hitung dan tulis ringkasan
    python -I src/eval/paired_bootstrap_c12.py --selftest   # uji logika terhadap cache 13 kelas lama (tanpa menulis apa pun)

Logika sama dengan paired_bootstrap.py dan compare_architectures.py (fungsi pencocokan diambil dari compare_architectures.py
lewat AST, jadi tidak butuh torch dan tidak ada salinan logika). Prediksi dari cache runs/compare/<nama>/fold_k.pkl.
Jumlah kelas dibaca dari cache. Verifikasi: CI per sistem harus sama (4 desimal) dengan results/compare/<nama>_summary.csv,
kalau tidak, skrip berhenti dan tidak menulis ringkasan.

Keluaran: results/compare/paired_bootstrap_c12_summary.csv
"""
import argparse
import ast
import csv
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
THR, NBOOT, SEED = 0.5, 1000, 0
GRID = np.arange(0.05, 0.951, 0.05)
NEED = {"greedy_match", "_mean", "_div", "counts_at", "summarize", "choose_tau"}

COMPARES = {"base": "compare_c12_s0", "B1": "compare_c12_B1_s0", "B3": "compare_c12_B3_s0", "B4": "compare_c12_B4_s0"}
SYSTEMS = {"two_base": ("base", "two_stage"), "single_base": ("base", "single_stage"), "single_B1": ("B1", "single_stage"),
           "two_B3": ("B3", "two_stage"), "two_B4": ("B4", "two_stage")}
PAIRS = [("a. Two-stage baseline - Single-stage baseline", "two_base", "single_base"),
         ("b. Single-stage B1 (scale off) - Single-stage baseline", "single_B1", "single_base"),
         ("c. Two-stage baseline - Single-stage B1 (scale off)", "two_base", "single_B1"),
         ("d. Two-stage B3 (ColorJitter off) - Two-stage baseline", "two_B3", "two_base"),
         ("e. Two-stage B4 (jitter box off) - Two-stage baseline", "two_B4", "two_base")]
COL = {"two_stage": "CI/std two_stage", "single_stage": "CI/std single_stage"}


def load_funcs():
    tree = ast.parse((ROOT / "src" / "eval" / "compare_architectures.py").read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in NEED]
    assert {n.name for n in body} == NEED
    ns = {"np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), "compare_architectures(subset)", "exec"), ns)
    return ns


def load_cache(cname):
    cfg = yaml.safe_load(open(ROOT / "configs" / f"{cname}.yaml"))
    assert cfg.get("bootstrap", 1000) == NBOOT and cfg.get("seed", 0) == SEED and cfg.get("iou_match", 0.5) == THR, cname
    return cfg, [pickle.load(open(ROOT / "runs" / "compare" / cname / f"fold_{k}.pkl", "rb")) for k in range(cfg["n_folds"])]


def n_classes(caches):
    m = -1
    for folds in caches:
        for d in folds:
            for arch in d.values():
                for sp in ("val", "test"):
                    for im in arch[sp]:
                        for key in ("cls", "gt_cls"):
                            if len(im[key]):
                                m = max(m, int(im[key].max()))
    return m + 1


def counts(F, folds, arch, nc):
    cnts, names = [], []
    for d in folds:
        tau, _ = F["choose_tau"](d[arch]["val"], GRID, nc, THR)
        cnts.append(np.stack([F["counts_at"](im, tau, nc, THR) for im in d[arch]["test"]]))
        names += [im["name"] for im in d[arch]["test"]]
    return np.concatenate(cnts), names


def parse_ci(path, which):
    for r in csv.DictReader(open(path, newline="")):
        if r["metrik"] == "e2e_macro_f1":
            m = re.match(r"\[([-+0-9.]+), ([-+0-9.]+)\]", r[which])
            return float(r[which.replace("CI/std ", "")]), float(m.group(1)), float(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    F = load_funcs()
    if a.selftest:
        compares, systems, pairs = {"old": "compare_s0"}, {"two": ("old", "two_stage"), "single": ("old", "single_stage")}, []
    else:
        compares, systems, pairs = COMPARES, SYSTEMS, PAIRS
    data = {k: load_cache(v)[1] for k, v in compares.items()}
    nc = n_classes(list(data.values()))
    print(f"jumlah kelas dari cache: {nc}")

    cnt, nm = {}, {}
    for sk, (ck, arch) in systems.items():
        cnt[sk], nm[sk] = counts(F, data[ck], arch, nc)
    ref = next(iter(nm.values()))
    assert all(v == ref for v in nm.values()), "urutan gambar test berbeda antar sistem"
    n = len(ref)
    rng = np.random.default_rng(SEED)
    idxs = [rng.integers(0, n, n) for _ in range(NBOOT)]
    print(f"n gambar test gabungan: {n}; resampel {NBOOT}; seed {SEED}; urutan gambar identik antar sistem: ya")
    boots = {k: np.array([F["summarize"](c[i].sum(0), nc)["e2e_macro_f1"] for i in idxs]) for k, c in cnt.items()}
    point = {k: F["summarize"](c.sum(0), nc)["e2e_macro_f1"] for k, c in cnt.items()}

    print("\nVERIFIKASI CI per sistem vs results/compare/<nama>_summary.csv (e2e macro-F1)")
    ok_all = True
    for sk, (ck, arch) in systems.items():
        cname = compares[ck]
        lo, hi = np.percentile(boots[sk], [2.5, 97.5])
        fp, flo, fhi = parse_ci(ROOT / "results" / "compare" / f"{cname}_summary.csv", COL[arch])
        ok = round(point[sk], 4) == fp and round(lo, 4) == flo and round(hi, 4) == fhi
        ok_all &= ok
        print(f"{sk:<12}{cname:<22}{point[sk]:.4f} [{lo:.4f}, {hi:.4f}]  file: {fp:.4f} [{flo:.4f}, {fhi:.4f}]  {'cocok' if ok else 'TIDAK COCOK'}")
    if not ok_all:
        sys.exit("\nBERHENTI: CI tidak cocok dengan file compare, tidak ada ringkasan ditulis.")
    print("\nSemua CI per sistem cocok sampai 4 desimal.")
    if a.selftest:
        print("SELFTEST lolos. Tidak ada file ditulis.")
        return

    rows = []
    for label, ka, kb in pairs:
        d = boots[ka] - boots[kb]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append([label, f"{point[ka] - point[kb]:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}", "ya" if lo <= 0 <= hi else "tidak", f"{np.median(d):+.4f}"])
    out = ROOT / "results" / "compare" / "paired_bootstrap_c12_summary.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pasangan", "delta_e2e_macro_f1", "ci95_bawah", "ci95_atas", "CI_memuat_nol", "median_bootstrap"])
        w.writerows(rows)
    print(f"\nDitulis {out}\n")
    for r in rows:
        print(f"{r[0]:<60}{r[1]:>9}  [{r[2]}, {r[3]}]  memuat nol: {r[4]}")


if __name__ == "__main__":
    main()
