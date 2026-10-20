"""Jalankan beberapa config Stage 2 berurutan, lalu cetak tabel perbandingan.

Letakkan di  src/stage2/run_ablation_stage2.py  dan jalankan dari ROOT proyek:

    python src/stage2/run_ablation_stage2.py CONFIG1 CONFIG2 CONFIG3 ... [--out NAMA]

Contoh:
    python src/stage2/run_ablation_stage2.py configs/stage2_gtjitter.yaml configs/stage2_inp160.yaml --out ablation_round2

Aturan:
  * Config PERTAMA dianggap baseline untuk tabel delta.
  * Config yang CSV hasilnya sudah ada di results/stage2/ dilewati (aman dilanjutkan kalau terputus).
  * Tanpa argumen config, memakai DEFAULT di bawah.
  * Ringkasan disimpan di results/stage2/<NAMA>.csv (bawaan: ablation_summary).
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "stage2"

DEFAULT = [
    "configs/stage2_gtjitter.yaml",    # baseline
    "configs/stage2_cw1.yaml",         # class_weight_power: 1.0
    "configs/stage2_inp224.yaml",      # input_size: 224
    "configs/stage2_ls01.yaml",        # label_smoothing: 0.1 + weight_decay: 0.05
]

METRICS = ["acc", "bal_acc", "macro_f1", "weighted_f1"]


def run_config(config_path):
    cmd = [sys.executable, str(ROOT / "src/stage2/train_stage2.py"), "--config", str(config_path)]
    print(f"\n{'=' * 60}\nMenjalankan: {config_path}\n{'=' * 60}")
    return subprocess.run(cmd, cwd=ROOT).returncode == 0


def read_mean(csv_path):
    for row in csv.DictReader(open(csv_path)):
        if row["fold"] == "mean":
            return row
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="*", help="daftar file config; yang pertama = baseline")
    ap.add_argument("--out", default="ablation_summary", help="nama file ringkasan (tanpa .csv)")
    args = ap.parse_args()

    paths = []
    for c in (args.configs or DEFAULT):
        p = Path(c)
        paths.append(p if p.is_absolute() else ROOT / p)

    summary = []
    for cfg_path in paths:
        name = yaml.safe_load(open(cfg_path))["name"]
        csv_path = RES / f"{name}.csv"
        if csv_path.exists():
            print(f"\n[LEWATI] {name} - CSV sudah ada")
        elif not run_config(cfg_path):
            print(f"\n[ERROR] {name} gagal, lanjut ke config berikutnya")
            continue
        row = read_mean(csv_path) if csv_path.exists() else None
        if row:
            summary.append({"name": name, **{m: row.get(m, "?") for m in METRICS}})

    if not summary:
        print("\nTidak ada hasil yang bisa dibandingkan.")
        return

    hdr = f"{'config':<34}" + "".join(f"{m:>12}" for m in METRICS)
    print(f"\n{'=' * len(hdr)}\nPERBANDINGAN ABLATION STAGE 2\n{'=' * len(hdr)}")
    print(hdr)
    print("-" * len(hdr))
    base = summary[0]
    for i, r in enumerate(summary):
        print(f"{r['name']:<34}" + "".join(f"{r[m]:>12}" for m in METRICS) + ("  <- baseline" if i == 0 else ""))

    if len(summary) > 1:
        print("\nDelta terhadap baseline (positif = lebih baik):")
        print("-" * len(hdr))
        for r in summary[1:]:
            line = f"{r['name']:<34}"
            for m in METRICS:
                try:
                    line += f"{float(r[m]) - float(base[m]):>+12.4f}"
                except (TypeError, ValueError):
                    line += f"{'?':>12}"
            print(line)

    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f"{args.out}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name"] + METRICS)
        w.writeheader()
        w.writerows(summary)
    print(f"\nRingkasan disimpan: {out}")


if __name__ == "__main__":
    main()
