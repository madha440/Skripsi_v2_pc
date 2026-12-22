"""Batch 1: Figur analisis efisiensi Jetson AGX Xavier (BAB V).

Menghasilkan dua figur dari data log asli di results/jetson_e2e/:
1. fig5_rincian_latensi_jetson.{png,svg}
   (a) Rincian rata-rata latensi end-to-end per tahap (FP32 & FP16, n=33 citra uji).
   (b) Hubungan latensi end-to-end FP16 terhadap jumlah sel terdeteksi per citra.
2. fig5_uji_termal_10menit_jetson.{png,svg}
   (a) Deret waktu konsumsi daya total (W) selama uji termal kontinu 10 menit (FP16).
   (b) Deret waktu suhu GPU (C) selama uji termal kontinu 10 menit (FP16).
   (c) Stabilitas throughput per menit (FPS) terhadap ambang hard constraint 15 FPS.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from style_skripsi import (
    ARSIR_TAHAP,
    LEBAR_A4_MM,
    WARNA,
    WARNA_TAHAP,
    fmt_id,
    formatter_koma,
    gaya_skripsi,
    label_panel,
    mm_ke_inci,
    simpan_figur,
)

DIR_JETSON = ROOT / "results" / "jetson_e2e"
DIR_OUT = ROOT / "results" / "figures" / "skripsi_v2"

RAIL_RE = re.compile(r"\b([A-Z0-9_]+) (\d+)mW/(\d+)mW")
TEMP_RE = re.compile(r"\b(GPU|CPU)@([\d.]+)C")
TS_RE = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})")


def baca_pergambar(path_csv: Path) -> dict[str, np.ndarray]:
    """Baca CSV latensi per citra (median 5 ulangan per citra)."""
    kolom = ["n_det", "pre_ms", "s1_ms", "nms_ms", "mask_ms", "crop_ms", "s2_ms", "total_ms"]
    data = {k: [] for k in kolom}
    with path_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k in kolom:
                data[k].append(float(row[k]))
    return {k: np.asarray(v, dtype=float) for k, v in data.items()}


def parse_tegra_series(path_tegra: Path) -> dict[str, np.ndarray]:
    """Urai berkas tegrastats menjadi deret waktu relatif (menit), daya total (W), dan suhu GPU (C)."""
    waktu_s: list[float] = []
    daya_w: list[float] = []
    suhu_gpu: list[float] = []
    t0: datetime | None = None

    with path_tegra.open(encoding="utf-8", errors="ignore") as f:
        baris_all = f.readlines()

    # tegrastats --interval 500 menghasilkan timestamp beresolusi 1 detik (sering 2 sampel/detik);
    # gunakan indeks waktu linier berbasis durasi total 600 s / n_sampel agar tidak bertumpuk di detik bulat,
    # sekaligus tetap cocok dengan rentang timestamp aktual.
    timestamps: list[datetime] = []
    for ln in baris_all:
        rails = {k: int(c) for k, c, _ in RAIL_RE.findall(ln)}
        temps = dict(TEMP_RE.findall(ln))
        m_ts = TS_RE.match(ln)
        if not rails or "GPU" not in temps:
            continue
        if m_ts:
            dt = datetime.strptime(m_ts.group(1), "%m-%d-%Y %H:%M:%S")
            if t0 is None:
                t0 = dt
            timestamps.append(dt)
        daya_w.append(sum(rails.values()) / 1000.0)
        suhu_gpu.append(float(temps["GPU"]))

    n = len(daya_w)
    durasi_total_s = (timestamps[-1] - timestamps[0]).total_seconds() if len(timestamps) >= 2 else 600.0
    waktu_menit = np.linspace(0.0, durasi_total_s / 60.0, n)
    return {
        "menit": waktu_menit,
        "daya_w": np.asarray(daya_w, dtype=float),
        "suhu_gpu": np.asarray(suhu_gpu, dtype=float),
        "durasi_s": np.array([durasi_total_s]),
    }


def rata_bergerak(y: np.ndarray, jendela: int = 19) -> np.ndarray:
    """Rata-rata bergerak terpusat dengan panjang jendela ganjil (~10 detik pada 2 Hz)."""
    if len(y) < jendela:
        return y.copy()
    pad = jendela // 2
    y_pad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(jendela, dtype=float) / jendela
    return np.convolve(y_pad, kernel, mode="valid")


def buat_figur_latensi() -> dict[str, Path]:
    """Bangun Figur 1: Rincian latensi per tahap + sensitivitas kepadatan sel."""
    ring_fp32 = json.loads((DIR_JETSON / "fp32" / "ringkasan.json").read_text(encoding="utf-8"))
    ring_fp16 = json.loads((DIR_JETSON / "fp16_r2" / "ringkasan.json").read_text(encoding="utf-8"))
    csv_two_fp16 = baca_pergambar(DIR_JETSON / "fp16_r2" / "two_stage_pergambar.csv")
    csv_sin_fp16 = baca_pergambar(DIR_JETSON / "fp16_r2" / "single_stage_pergambar.csv")

    konfigurasi = [
        ("Two-Stage\nFP32", ring_fp32["arsitektur"]["two_stage"]),
        ("Two-Stage\nFP16", ring_fp16["arsitektur"]["two_stage"]),
        ("Single-Stage\nFP32", ring_fp32["arsitektur"]["single_stage"]),
        ("Single-Stage\nFP16", ring_fp16["arsitektur"]["single_stage"]),
    ]

    urutan_tahap = [
        ("pre", "Pra-proses"),
        ("s1", "Inferensi YOLO (S1 / MTL)"),
        ("nms", "Decode + NMS"),
        ("mask", "Generasi mask"),
        ("crop", "Crop 96 px"),
        ("s2", "Stage 2 (MobileNetV3)"),
    ]

    with gaya_skripsi():
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2,
            figsize=mm_ke_inci(LEBAR_A4_MM, 84.0),
            gridspec_kw={"width_ratios": [1.18, 1.0]},
            layout="constrained",
        )

        # --- Panel (a): Stacked horizontal bar ---
        y_pos = np.arange(len(konfigurasi))
        kiri = np.zeros(len(konfigurasi), dtype=float)
        tinggi_bar = 0.56

        for kunci, label_t in urutan_tahap:
            nilai = np.array([cfg["tahap_ms_rata"][kunci] for _, cfg in konfigurasi], dtype=float)
            ax_a.barh(
                y_pos, nilai, left=kiri, height=tinggi_bar,
                color=WARNA_TAHAP[kunci],
                edgecolor="#222222",
                linewidth=0.5,
                hatch=ARSIR_TAHAP[kunci],
                label=label_t,
            )
            # Label nilai di dalam segmen yang cukup lebar (>= 10 ms) dengan kotak latar agar tidak bertabrakan dengan arsiran
            for idx, v in enumerate(nilai):
                if v >= 10.0:
                    teks_warna = "#FFFFFF" if kunci in ("s1", "mask", "s2") else "#111111"
                    ax_a.text(
                        kiri[idx] + v / 2.0, y_pos[idx], fmt_id(v, 1),
                        ha="center", va="center", fontsize=6.9,
                        fontweight="bold", color=teks_warna,
                        bbox={"facecolor": WARNA_TAHAP[kunci], "edgecolor": "none", "pad": 0.55},
                    )
            kiri += nilai

        # Total latensi di ujung kanan batang
        for idx, (_, cfg) in enumerate(konfigurasi):
            tot = cfg["latensi_ms_rata"]
            ax_a.text(
                kiri[idx] + 1.8, y_pos[idx], f"{fmt_id(tot, 1)} ms",
                ha="left", va="center", fontsize=7.8, fontweight="bold", color="#111111",
            )

        ax_a.set_yticks(y_pos)
        ax_a.set_yticklabels([nama for nama, _ in konfigurasi])
        ax_a.invert_yaxis()
        ax_a.set_xlim(0, 116)
        ax_a.set_xlabel("Latensi rata-rata per citra (ms)")
        ax_a.set_title("(a) Rincian latensi per tahap (n = 33)", loc="left")
        ax_a.xaxis.set_major_formatter(formatter_koma(0))
        ax_a.grid(axis="x", linestyle="-", alpha=0.6)
        ax_a.grid(axis="y", visible=False)

        # --- Panel (b): Scatter latensi vs jumlah deteksi (FP16) ---
        x_two, y_two = csv_two_fp16["n_det"], csv_two_fp16["total_ms"]
        x_sin, y_sin = csv_sin_fp16["n_det"], csv_sin_fp16["total_ms"]

        ax_b.scatter(
            x_two, y_two,
            color=WARNA["two_stage"], marker="o", s=24, alpha=0.82,
            edgecolors="#FFFFFF", linewidths=0.4,
            label="Two-Stage FP16",
            zorder=3,
        )
        ax_b.scatter(
            x_sin, y_sin,
            color=WARNA["single_stage"], marker="s", s=22, alpha=0.82,
            edgecolors="#FFFFFF", linewidths=0.4,
            label="Single-Stage FP16",
            zorder=3,
        )

        # Garis tren linier (OLS) sebagai konteks kemiringan ms/sel
        m_two, b_two = np.polyfit(x_two, y_two, 1)
        m_sin, b_sin = np.polyfit(x_sin, y_sin, 1)
        xg_two = np.linspace(x_two.min(), x_two.max(), 50)
        xg_sin = np.linspace(x_sin.min(), x_sin.max(), 50)

        ax_b.plot(
            xg_two, m_two * xg_two + b_two,
            color=WARNA["two_stage"], linestyle="-", linewidth=1.3, zorder=2,
        )
        ax_b.plot(
            xg_sin, m_sin * xg_sin + b_sin,
            color=WARNA["single_stage"], linestyle="--", linewidth=1.3, zorder=2,
        )

        # Anotasi kemiringan langsung dekat ujung garis
        ax_b.text(
            124, 126,
            f"+{fmt_id(m_two, 2)} ms/sel",
            color=WARNA["two_stage"], fontsize=7.5, fontweight="bold",
            ha="left", va="center",
        )
        ax_b.text(
            116, 48,
            f"+{fmt_id(m_sin, 2)} ms/sel",
            color=WARNA["single_stage"], fontsize=7.5, fontweight="bold",
            ha="left", va="center",
        )

        ax_b.set_xlim(40, 180)
        ax_b.set_ylim(30, 150)
        ax_b.set_xlabel("Jumlah sel terdeteksi per citra")
        ax_b.set_ylabel("Latensi end-to-end (ms)")
        ax_b.set_title("(b) Latensi vs. kepadatan sel (FP16)", loc="left")
        ax_b.xaxis.set_major_formatter(formatter_koma(0))
        ax_b.yaxis.set_major_formatter(formatter_koma(0))
        ax_b.legend(
            loc="upper left",
            frameon=True,
            fontsize=7.4,
            handletextpad=0.4,
        )

        # Legenda tahap penuh di bawah figur (didukung penuh oleh layout="constrained")
        handles_a, labels_a = ax_a.get_legend_handles_labels()
        fig.legend(
            handles_a, labels_a,
            loc="outside lower center",
            ncol=3,
            frameon=True,
            fontsize=7.4,
            handlelength=1.4,
            columnspacing=1.0,
        )

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig5_rincian_latensi_jetson",
            provenansi={
                "sumber_data": [
                    "results/jetson_e2e/fp32/ringkasan.json",
                    "results/jetson_e2e/fp16_r2/ringkasan.json",
                    "results/jetson_e2e/fp16_r2/two_stage_pergambar.csv",
                    "results/jetson_e2e/fp16_r2/single_stage_pergambar.csv",
                ],
                "transformasi": [
                    "Rata-rata per tahap diambil langsung dari ringkasan.json (n=33 citra uji Fold 0, 5 ulangan median per citra).",
                    "Panel (b) menampilkan seluruh 33 titik mentah tanpa penyaringan dan garis tren linier OLS (ms/sel).",
                ],
                "slope_ms_per_sel": {
                    "two_stage_fp16": round(float(m_two), 4),
                    "single_stage_fp16": round(float(m_sin), 4),
                },
            },
        )
        plt.close(fig)
        return out


def buat_figur_termal() -> dict[str, Path]:
    """Bangun Figur 2: Deret waktu daya, suhu GPU, dan FPS uji termal 10 menit (FP16)."""
    dir_t = DIR_JETSON / "fp16_termal"
    ring = json.loads((dir_t / "ringkasan.json").read_text(encoding="utf-8"))
    ts_two = parse_tegra_series(dir_t / "two_stage_sustain.tegra")
    ts_sin = parse_tegra_series(dir_t / "single_stage_sustain.tegra")

    idle_two_w = ring["arsitektur"]["two_stage"]["kontinu"]["idle"]["daya_total_mW_rata"] / 1000.0
    idle_sin_w = ring["arsitektur"]["single_stage"]["kontinu"]["idle"]["daya_total_mW_rata"] / 1000.0
    rata_two_w = ring["arsitektur"]["two_stage"]["kontinu"]["kontinu"]["daya_total_mW_rata"] / 1000.0
    rata_sin_w = ring["arsitektur"]["single_stage"]["kontinu"]["kontinu"]["daya_total_mW_rata"] / 1000.0

    maks_suhu_two = ring["arsitektur"]["two_stage"]["kontinu"]["kontinu"]["suhu_GPU_C_maks"]
    maks_suhu_sin = ring["arsitektur"]["single_stage"]["kontinu"]["kontinu"]["suhu_GPU_C_maks"]

    fps_two = np.asarray(ring["arsitektur"]["two_stage"]["kontinu"]["FPS_per_menit"], dtype=float)
    fps_sin = np.asarray(ring["arsitektur"]["single_stage"]["kontinu"]["FPS_per_menit"], dtype=float)
    menit_fps = np.arange(1, len(fps_two) + 1, dtype=float)

    with gaya_skripsi():
        fig, (ax_p, ax_t, ax_f) = plt.subplots(
            3, 1,
            figsize=mm_ke_inci(LEBAR_A4_MM, 122.0),
            sharex=True,
            gridspec_kw={"height_ratios": [1.15, 1.0, 0.95]},
            layout="constrained",
        )

        # --- Panel (a): Konsumsi daya total (W) ---
        ax_p.plot(
            ts_two["menit"], ts_two["daya_w"],
            color=WARNA["two_stage"], alpha=0.22, linewidth=0.55, rasterized=False,
        )
        ax_p.plot(
            ts_sin["menit"], ts_sin["daya_w"],
            color=WARNA["single_stage"], alpha=0.22, linewidth=0.55, rasterized=False,
        )
        ax_p.plot(
            ts_two["menit"], rata_bergerak(ts_two["daya_w"], 19),
            color=WARNA["two_stage"], linestyle="-", linewidth=1.6,
            label=f"Two-Stage FP16 (rata-rata {fmt_id(rata_two_w, 1)} W)",
        )
        ax_p.plot(
            ts_sin["menit"], rata_bergerak(ts_sin["daya_w"], 19),
            color=WARNA["single_stage"], linestyle="--", linewidth=1.6,
            label=f"Single-Stage FP16 (rata-rata {fmt_id(rata_sin_w, 1)} W)",
        )
        ax_p.axhline(
            (idle_two_w + idle_sin_w) / 2.0,
            color=WARNA["abu_sedang"], linestyle=":", linewidth=1.0,
            label=f"Baseline idle (~{fmt_id((idle_two_w + idle_sin_w) / 2.0, 1)} W)",
        )

        ax_p.set_ylim(0, 29.5)
        ax_p.set_ylabel("Daya total (W)")
        ax_p.set_title("Profil daya, suhu GPU, dan throughput selama uji kontinu 10 menit (FP16, MAXN)")
        ax_p.yaxis.set_major_formatter(formatter_koma(0))
        ax_p.legend(loc="upper right", ncol=2, fontsize=7.3, handlelength=2.0)
        label_panel(ax_p, "a", x=-0.10, y=1.04)

        # --- Panel (b): Suhu GPU (C) ---
        ax_t.plot(
            ts_two["menit"], ts_two["suhu_gpu"],
            color=WARNA["two_stage"], alpha=0.25, linewidth=0.6,
        )
        ax_t.plot(
            ts_sin["menit"], ts_sin["suhu_gpu"],
            color=WARNA["single_stage"], alpha=0.25, linewidth=0.6,
        )
        ax_t.plot(
            ts_two["menit"], rata_bergerak(ts_two["suhu_gpu"], 19),
            color=WARNA["two_stage"], linestyle="-", linewidth=1.6,
            label=f"Two-Stage FP16 (maks {fmt_id(maks_suhu_two, 1)} °C)",
        )
        ax_t.plot(
            ts_sin["menit"], rata_bergerak(ts_sin["suhu_gpu"], 19),
            color=WARNA["single_stage"], linestyle="--", linewidth=1.6,
            label=f"Single-Stage FP16 (maks {fmt_id(maks_suhu_sin, 1)} °C)",
        )
        ax_t.text(
            9.85, 42.6,
            "Ambang hard constraint: ≤ 80 °C (jauh di atas rentang operasi)",
            ha="right", va="top", fontsize=7.4, color=WARNA["batas"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF5F7", "edgecolor": WARNA["batas"], "linewidth": 0.6},
        )
        ax_t.set_ylim(30, 44)
        ax_t.set_ylabel("Suhu GPU (°C)")
        ax_t.yaxis.set_major_formatter(formatter_koma(0))
        ax_t.legend(loc="lower right", ncol=2, fontsize=7.4, handlelength=2.0)
        label_panel(ax_t, "b", x=-0.10, y=1.04)

        # --- Panel (c): Throughput per menit (FPS) ---
        ax_f.axhline(
            15.0, color=WARNA["batas"], linestyle="-.", linewidth=1.1,
            label="Ambang hard constraint (15 FPS)",
            zorder=2,
        )
        ax_f.plot(
            menit_fps, fps_two,
            color=WARNA["two_stage"], linestyle="-", marker="o", markersize=4.2,
            linewidth=1.4, label=f"Two-Stage FP16 (rata-rata {fmt_id(ring['arsitektur']['two_stage']['kontinu']['FPS'], 1)} FPS)",
            zorder=3,
        )
        ax_f.plot(
            menit_fps, fps_sin,
            color=WARNA["single_stage"], linestyle="--", marker="s", markersize=4.0,
            linewidth=1.4, label=f"Single-Stage FP16 (rata-rata {fmt_id(ring['arsitektur']['single_stage']['kontinu']['FPS'], 1)} FPS)",
            zorder=3,
        )
        ax_f.set_xlim(0, 10)
        ax_f.set_xticks(np.arange(0, 11, 1))
        ax_f.set_ylim(8.5, 21.0)
        ax_f.set_xlabel("Waktu uji kontinu (menit)")
        ax_f.set_ylabel("Throughput (FPS)")
        ax_f.xaxis.set_major_formatter(formatter_koma(0))
        ax_f.yaxis.set_major_formatter(formatter_koma(0))
        ax_f.legend(loc="lower right", ncol=2, fontsize=7.3, handlelength=2.0)
        label_panel(ax_f, "c", x=-0.10, y=1.04)

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig5_uji_termal_10menit_jetson",
            provenansi={
                "sumber_data": [
                    "results/jetson_e2e/fp16_termal/ringkasan.json",
                    "results/jetson_e2e/fp16_termal/two_stage_sustain.tegra",
                    "results/jetson_e2e/fp16_termal/single_stage_sustain.tegra",
                ],
                "transformasi": [
                    "Daya total = jumlah seluruh rail daya INA3221 pada tegrastats (interval ~500 ms, n=1.152 sampel/arsitektur).",
                    "Garis tebal pada panel (a) dan (b) adalah rata-rata bergerak terpusat 19 sampel (~10 s); data mentah tetap ditampilkan transparan di latar.",
                    "Panel (c) menampilkan FPS per menit penuh (menit 1-9) dari ringkasan.json.",
                ],
                "ringkasan_terverifikasi": {
                    "two_stage_daya_W": round(rata_two_w, 2),
                    "single_stage_daya_W": round(rata_sin_w, 2),
                    "two_stage_suhu_maks_C": maks_suhu_two,
                    "single_stage_suhu_maks_C": maks_suhu_sin,
                    "two_stage_fps": ring["arsitektur"]["two_stage"]["kontinu"]["FPS"],
                    "single_stage_fps": ring["arsitektur"]["single_stage"]["kontinu"]["FPS"],
                },
            },
        )
        plt.close(fig)
        return out


if __name__ == "__main__":
    out1 = buat_figur_latensi()
    print("Selesai figur 1:", out1["png"])
    out2 = buat_figur_termal()
    print("Selesai figur 2:", out2["png"])
