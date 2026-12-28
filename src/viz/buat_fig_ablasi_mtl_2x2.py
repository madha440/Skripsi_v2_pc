"""Buat figur publikasi ablasi faktorial 2x2 komponen single-stage MTL (12 kelas, 5-fold, 2 seed).

Membaca angka langsung dari berkas CSV hasil terverifikasi:
  - results/compare/compare_c12_{plain,headonly,wlossonly}_s{0,1}_summary.csv
  - results/compare/compare_c12_s{0,1}_summary.csv
  - results/compare/paired_bootstrap_c12_mtl_abl_summary.csv
  - results/single_stage/mtl_{plain,headonly,wlossonly,head_wloss}_640_s0_c12.csv

Keluaran di results/figures/skripsi_v2/:
  - fig5_ablasi_mtl_2x2.png (600 DPI)
  - fig5_ablasi_mtl_2x2.svg
  - fig5_ablasi_mtl_2x2_manifest.json
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "viz"))

from style_skripsi import (  # noqa: E402
    LEBAR_A4_MM,
    WARNA,
    fmt_id,
    formatter_koma,
    gaya_skripsi,
    label_panel,
    mm_ke_inci,
    simpan_figur,
)


def baca_e2e_macro_f1(summary_csv: Path, kolom: str) -> float:
    with summary_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["metrik"] == "e2e_macro_f1":
                m = re.match(r"^([0-9.]+)", row[kolom].strip())
                assert m, f"Format tidak dikenali di {summary_csv}: {row[kolom]}"
                return float(m.group(1))
    raise ValueError(f"e2e_macro_f1 tidak ditemukan di {summary_csv}")


def baca_params_gflops(ss_csv: Path) -> tuple[float, float]:
    with ss_csv.open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
        return float(row["params_M"]), float(row["gflops"])


def baca_bootstrap(boot_csv: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with boot_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["pasangan"]] = {
                "d0": float(row["delta_s0"]),
                "d1": float(row["delta_s1"]),
                "mean": float(row["delta_rata2_2seed"]),
                "lo": float(row["ci95_bawah_rata2"]),
                "hi": float(row["ci95_atas_rata2"]),
            }
    return out


def main() -> None:
    cmp_dir = ROOT / "results" / "compare"
    ss_dir = ROOT / "results" / "single_stage"
    out_dir = ROOT / "results" / "figures" / "skripsi_v2"

    varian = [
        ("A0\nPolos\n(2,86 M)", "compare_c12_plain", "mtl_plain_640_s0_c12.csv", WARNA["abu_sedang"]),
        ("A1\n+Residual\n(3,03 M)", "compare_c12_headonly", "mtl_headonly_640_s0_c12.csv", WARNA["aksen_oranye"]),
        ("A2\n+BCE\n(2,86 M)", "compare_c12_wlossonly", "mtl_wlossonly_640_s0_c12.csv", WARNA["b1"]),
        ("A3\nMTL penuh\n(3,03 M)", "compare_c12", "mtl_head_wloss_640_s0_c12.csv", WARNA["single_stage"]),
    ]

    s0_vals, s1_vals, means, labels, colors, gf_txt = [], [], [], [], [], []
    for lbl, pref, ss_name, col in varian:
        v0 = baca_e2e_macro_f1(cmp_dir / f"{pref}_s0_summary.csv", "single_stage")
        v1 = baca_e2e_macro_f1(cmp_dir / f"{pref}_s1_summary.csv", "single_stage")
        _pm, gf = baca_params_gflops(ss_dir / ss_name)
        s0_vals.append(v0)
        s1_vals.append(v1)
        means.append((v0 + v1) / 2.0)
        labels.append(lbl)
        colors.append(col)
        gf_txt.append(f"{fmt_id(gf, 2)}\nGFLOPs")

    two_s0 = baca_e2e_macro_f1(cmp_dir / "compare_c12_s0_summary.csv", "two_stage")
    two_s1 = baca_e2e_macro_f1(cmp_dir / "compare_c12_s1_summary.csv", "two_stage")
    two_mean = (two_s0 + two_s1) / 2.0

    boot = baca_bootstrap(cmp_dir / "paired_bootstrap_c12_mtl_abl_summary.csv")
    delta_specs = [
        ("A1 − A0\n(+Residual saja)", "a. +Blok residual saja (A1) - YOLO11n-seg polos (A0)", WARNA["aksen_oranye"]),
        ("A2 − A0\n(+BCE saja)", "b. +BCE berbobot saja (A2) - YOLO11n-seg polos (A0)", WARNA["b1"]),
        ("A3 − A0\n(MTL penuh)", "c. Single-stage MTL penuh (A3) - YOLO11n-seg polos (A0)", WARNA["single_stage"]),
        ("A3 − A2\n(Efek residual\ndi atas BCE)", "e. Single-stage MTL penuh (A3) - +BCE berbobot saja (A2)", WARNA["aksen_ungu"]),
    ]

    with gaya_skripsi():
        fig, (ax1, ax2) = plt.subplots(
            1, 2,
            figsize=mm_ke_inci(LEBAR_A4_MM + 18.0, 76.0),
            gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.42},
        )

        # Panel (a): e2e macro-F1 per varian + titik seed 0/1 + garis referensi two-stage
        x = np.arange(len(varian))
        bars = ax1.bar(
            x, means, width=0.60, color=colors, edgecolor="#222222", linewidth=0.7, alpha=0.88, zorder=3
        )
        ax1.scatter(x - 0.12, s0_vals, marker="o", s=24, facecolor="#FFFFFF", edgecolor="#111111", linewidth=0.9, zorder=5, label="Seed 0")
        ax1.scatter(x + 0.12, s1_vals, marker="^", s=26, facecolor="#111111", edgecolor="#111111", linewidth=0.8, zorder=5, label="Seed 1")

        ax1.axhline(two_mean, color=WARNA["two_stage"], linestyle="--", linewidth=1.1, zorder=2, label=f"Two-stage ({fmt_id(two_mean, 3)})")

        for xi, (bar, m, gt) in enumerate(zip(bars, means, gf_txt)):
            top_y = max(s0_vals[xi], s1_vals[xi], m)
            ax1.text(xi, top_y + 0.0055, fmt_id(m, 4), ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#111111")
            ax1.text(xi, 0.527, gt, ha="center", va="bottom", fontsize=6.2, color="#FFFFFF", fontweight="bold", linespacing=1.1)

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=7.5)
        ax1.set_ylabel("Macro-F1 end-to-end (5-fold)")
        ax1.set_ylim(0.52, 0.70)
        ax1.set_yticks([0.52, 0.56, 0.60, 0.64, 0.68])
        ax1.yaxis.set_major_formatter(formatter_koma(2))
        ax1.xaxis.grid(False)
        ax1.legend(loc="upper center", ncol=3, fontsize=6.6, handlelength=1.2, columnspacing=0.65, borderpad=0.32, framealpha=0.96)
        ax1.set_title("Perbandingan 2×2 Komponen MTL", pad=8)
        label_panel(ax1, "a", x=-0.16, y=1.05)

        # Panel (b): Forest plot selisih paired bootstrap 95% CI
        y = np.arange(len(delta_specs))[::-1]
        ax2.axvline(0.0, color="#444444", linestyle=":", linewidth=1.0, zorder=2)

        for yi, (lbl, key, col) in zip(y, delta_specs):
            d = boot[key]
            sig = not (d["lo"] <= 0.0 <= d["hi"])
            err_lo = d["mean"] - d["lo"]
            err_hi = d["hi"] - d["mean"]
            ax2.errorbar(
                d["mean"], yi,
                xerr=[[err_lo], [err_hi]],
                fmt="s" if sig else "o",
                color=col,
                ecolor=col,
                elinewidth=1.4,
                capsize=3.2,
                markersize=5.2,
                markerfacecolor=col if sig else "#FFFFFF",
                markeredgewidth=1.1,
                zorder=4,
            )
            tanda = "+" if d["mean"] >= 0 else "−"
            txt = f"{tanda}{fmt_id(abs(d['mean']), 4)}" + (" *" if sig else " (ns)")
            ax2.text(d["hi"] + 0.0022, yi, txt, va="center", ha="left", fontsize=7.2, fontweight="bold" if sig else "normal", color="#111111")

        ax2.set_yticks(y)
        ax2.set_yticklabels([s[0] for s in delta_specs], fontsize=7.3)
        ax2.set_xlabel("Selisih macro-F1 (CI 95% paired bootstrap)")
        ax2.set_xlim(-0.024, 0.056)
        ax2.set_xticks([-0.02, 0.00, 0.02, 0.04])
        ax2.set_xticklabels(["−0,02", "0,00", "0,02", "0,04"])
        ax2.yaxis.grid(False)
        ax2.set_title("Efek Tiap Komponen (* nyata)", pad=8)
        label_panel(ax2, "b", x=-0.30, y=1.05)

        fig.subplots_adjust(left=0.095, right=0.98, top=0.86, bottom=0.20)
        hasil = simpan_figur(
            fig,
            out_dir,
            "fig5_ablasi_mtl_2x2",
            provenansi={
                "skrip": "src/viz/buat_fig_ablasi_mtl_2x2.py",
                "sumber_data": [
                    "results/compare/compare_c12_{plain,headonly,wlossonly}_s{0,1}_summary.csv",
                    "results/compare/compare_c12_s{0,1}_summary.csv",
                    "results/compare/paired_bootstrap_c12_mtl_abl_summary.csv",
                ],
                "ringkasan_mean": {
                    "A0_polos": round(means[0], 4),
                    "A1_headonly": round(means[1], 4),
                    "A2_wlossonly": round(means[2], 4),
                    "A3_mtl_penuh": round(means[3], 4),
                    "two_stage": round(two_mean, 4),
                },
            },
            dpi=600,
        )
        plt.close(fig)
        print("Tersimpan:", hasil["png"])


if __name__ == "__main__":
    main()
