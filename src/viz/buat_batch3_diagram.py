"""Batch 3: Diagram arsitektur dan alur sistem (BAB III & BAB IV).

Menghasilkan dua diagram vektor tajam (600 DPI PNG + SVG) sesuai implementasi aktual repo:
1. fig3_blok_residual_mtl.{png,svg}  (BAB III)
   (a) Posisi modifikasi cabang klasifikasi (cv3) pada head Segment YOLO11n-seg (skala P3/P4/P5)
       beserta BCE berbobot (pos_weight).
   (b) Perbesaran internal blok residual Conv 3x3 (Bottleneck, e=0,5) berinisialisasi identitas.
2. fig4_flowchart_deployment_jetson.{png,svg}  (BAB IV)
   Flowchart konversi model dari PyTorch (.pt) di PC pelatihan ke ONNX (opset 17) hingga
   kompilasi TensorRT (FP32/FP16) dan pengujian di NVIDIA Jetson AGX Xavier (mode MAXN).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from style_skripsi import (
    LEBAR_A4_MM,
    WARNA,
    gaya_skripsi,
    mm_ke_inci,
    simpan_figur,
)

DIR_OUT = ROOT / "results" / "figures" / "skripsi_v2"


def gambar_kotak(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    teks: str,
    fc: str = "#F5F7FA",
    ec: str = "#333333",
    tc: str = "#111111",
    fs: float = 7.2,
    bold: bool = False,
    lw: float = 0.95,
    ls: str = "-",
    radius: float = 0.015,
) -> dict[str, tuple[float, float]]:
    """Gambar kotak membulat dengan dimensi tepi persis (tanpa pad berlebih) dan kembalikan titik jangkar."""
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        teks,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        linespacing=1.22,
        zorder=4,
    )
    return {
        "left": (x, y + h / 2.0),
        "right": (x + w, y + h / 2.0),
        "top": (x + w / 2.0, y + h),
        "bottom": (x + w / 2.0, y),
        "center": (x + w / 2.0, y + h / 2.0),
    }


def panah(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    warna: str = "#333333",
    lw: float = 1.0,
    ls: str = "-",
    shrink_a: float = 2.0,
    shrink_b: float = 2.0,
    rad: float = 0.0,
) -> None:
    """Gambar panah bersih antar dua titik dengan celah ujung seragam agar tidak menabrak garis kotak."""
    arr = patches.FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>",
        mutation_scale=9.5,
        linewidth=lw,
        linestyle=ls,
        color=warna,
        shrinkA=shrink_a,
        shrinkB=shrink_b,
        connectionstyle=f"arc3,rad={rad}",
        zorder=5,
    )
    ax.add_patch(arr)


def buat_figur_blok_residual_mtl() -> dict[str, Path]:
    """Bangun Figur 1 (BAB III): Modifikasi cabang klasifikasi (cv3) dan blok residual identitas."""
    with gaya_skripsi():
        fig, (ax_a, ax_b) = plt.subplots(
            2, 1,
            figsize=mm_ke_inci(LEBAR_A4_MM, 108.0),
            gridspec_kw={"height_ratios": [1.28, 1.0]},
            layout="constrained",
        )

        # ==================== PANEL (a): Head Segment per skala P3/P4/P5 ====================
        ax_a.set_xlim(0.0, 1.0)
        ax_a.set_ylim(0.0, 1.0)
        ax_a.axis("off")
        ax_a.set_title(
            "(a) Modifikasi cabang klasifikasi (cv3, mode extend) pada head Segment YOLO11n-seg",
            loc="left", fontsize=8.4, fontweight="bold", pad=4.0,
        )

        # Kotak input dari Neck
        b_neck = gambar_kotak(
            ax_a, 0.01, 0.34, 0.13, 0.32,
            "Peta fitur\nNeck FPN/PAN\n(P3, P4, P5)",
            fc="#EEF3F8", ec="#0072B2", tc="#111111", fs=7.0, bold=True, radius=0.02,
        )

        # Baris atas: Cabang Box (cv2) - tetap
        b_box = gambar_kotak(
            ax_a, 0.21, 0.74, 0.30, 0.18,
            "Cabang Kotak (cv2): tetap\n2× Conv 3×3 → Conv 1×1",
            fc="#F4F4F4", ec="#777777", tc="#333333", fs=6.9, radius=0.018,
        )
        b_loss_box = gambar_kotak(
            ax_a, 0.58, 0.74, 0.22, 0.18,
            "Regresi Bounding Box\n(CIoU + DFL loss)",
            fc="#FAFAFA", ec="#999999", tc="#444444", fs=6.8, radius=0.018,
        )

        # Baris tengah: Cabang Mask (cv4) - tetap
        b_mask = gambar_kotak(
            ax_a, 0.21, 0.48, 0.30, 0.18,
            "Cabang Mask (cv4 + Proto): tetap\n2× Conv 3×3 → 32 koefisien mask",
            fc="#F4F4F4", ec="#777777", tc="#333333", fs=6.9, radius=0.018,
        )
        b_loss_mask = gambar_kotak(
            ax_a, 0.58, 0.48, 0.22, 0.18,
            "Segmentasi Instans\n(BCE mask loss)",
            fc="#FAFAFA", ec="#999999", tc="#444444", fs=6.8, radius=0.018,
        )

        # Baris bawah: Cabang Klasifikasi (cv3) - DIMODIFIKASI (disorot kotak pembungkus tipis)
        wadah_cls = patches.FancyBboxPatch(
            (0.195, 0.04), 0.795, 0.365,
            boxstyle="round,pad=0,rounding_size=0.02",
            facecolor="#FFF9F5", edgecolor=WARNA["single_stage"],
            linewidth=0.85, linestyle="--", zorder=1,
        )
        ax_a.add_patch(wadah_cls)
        ax_a.text(
            0.21, 0.37, "Cabang Klasifikasi (cv3): dimodifikasi (single-stage MTL)",
            ha="left", va="center", fontsize=6.8, fontweight="bold", color=WARNA["single_stage"], zorder=2,
        )

        b_pre = gambar_kotak(
            ax_a, 0.21, 0.08, 0.17, 0.24,
            "2 Blok Pretrained\n(DWConv 3×3 +\nConv 1×1)",
            fc="#EAF3FA", ec="#0072B2", tc="#111111", fs=6.6, radius=0.016,
        )
        b_res = gambar_kotak(
            ax_a, 0.415, 0.08, 0.185, 0.24,
            "Blok Residual\nConv 3×3 (baru)\n[Inisialisasi Identitas]",
            fc="#D55E00", ec="#8C3B00", tc="#FFFFFF", fs=6.6, bold=True, radius=0.016,
        )
        b_pred = gambar_kotak(
            ax_a, 0.635, 0.08, 0.115, 0.24,
            "Prediktor\nConv 1×1\n(12 kelas)",
            fc="#EAF3FA", ec="#0072B2", tc="#111111", fs=6.6, radius=0.016,
        )
        b_bce = gambar_kotak(
            ax_a, 0.785, 0.08, 0.19, 0.24,
            "BCE Berbobot\npos_weight =\nmin((n_maks / n_c)^0,5;\n10)",
            fc="#EAF6F0", ec="#009E73", tc="#004D38", fs=6.1, bold=True, radius=0.016,
        )

        # Percabangan bersih dari Neck ke 3 jalur (garis bus vertikal di x = 0.17)
        x_bus = 0.17
        ax_a.plot([b_neck["right"][0], x_bus], [0.50, 0.50], color="#333333", lw=1.0, zorder=2)
        ax_a.plot([x_bus, x_bus], [0.20, 0.83], color="#333333", lw=1.0, zorder=2)
        panah(ax_a, (x_bus, 0.83), b_box["left"], warna="#555555", shrink_a=0, shrink_b=2)
        panah(ax_a, (x_bus, 0.57), b_mask["left"], warna="#555555", shrink_a=0, shrink_b=2)
        panah(ax_a, (x_bus, 0.20), b_pre["left"], warna=WARNA["single_stage"], lw=1.1, shrink_a=0, shrink_b=2)

        # Panah horizontal antar blok
        panah(ax_a, b_box["right"], b_loss_box["left"], warna="#555555")
        panah(ax_a, b_mask["right"], b_loss_mask["left"], warna="#555555")
        panah(ax_a, b_pre["right"], b_res["left"], warna="#333333")
        panah(ax_a, b_res["right"], b_pred["left"], warna="#333333")
        panah(ax_a, b_pred["right"], b_bce["left"], warna="#009E73")

        # ==================== PANEL (b): Perbesaran Internal Blok Residual ====================
        ax_b.set_xlim(0.0, 1.0)
        ax_b.set_ylim(0.0, 1.0)
        ax_b.axis("off")
        ax_b.set_title(
            "(b) Struktur internal blok residual Conv 3×3 (Bottleneck, shortcut = True, e = 0,5)",
            loc="left", fontsize=8.4, fontweight="bold", pad=4.0,
        )

        # Wadah utama blok residual
        wadah_b = patches.FancyBboxPatch(
            (0.145, 0.10), 0.71, 0.80,
            boxstyle="round,pad=0,rounding_size=0.025",
            facecolor="#FCFCFC", edgecolor="#888888",
            linewidth=0.8, linestyle=":", zorder=1,
        )
        ax_b.add_patch(wadah_b)

        # Input x dan Output y
        b_in = gambar_kotak(
            ax_b, 0.01, 0.34, 0.105, 0.32,
            "Masukan x\n(c kanal)",
            fc="#EAF3FA", ec="#0072B2", tc="#111111", fs=7.0, bold=True, radius=0.018,
        )
        b_out = gambar_kotak(
            ax_b, 0.885, 0.34, 0.105, 0.32,
            "Keluaran y\n(c kanal)",
            fc="#EAF3FA", ec="#0072B2", tc="#111111", fs=7.0, bold=True, radius=0.018,
        )

        # Jalur utama (bawah): Conv 3x3 (c -> c/2) -> Conv 3x3 (c/2 -> c) dengan BN gamma=0, beta=0
        b_c1 = gambar_kotak(
            ax_b, 0.21, 0.20, 0.22, 0.30,
            "Conv 3×3 (c → c/2)\n+ BatchNorm\n+ SiLU",
            fc="#FFFFFF", ec="#0072B2", tc="#111111", fs=7.0, radius=0.018,
        )
        b_c2 = gambar_kotak(
            ax_b, 0.49, 0.20, 0.25, 0.30,
            "Conv 3×3 (c/2 → c)\n+ BatchNorm (γ = 0, β = 0)\n+ SiLU",
            fc="#FFF0E6", ec=WARNA["single_stage"], tc="#8C2D00", fs=6.9, bold=True, lw=1.2, radius=0.018,
        )

        # Lingkaran penjumlahan (+)
        cx_add, cy_add, r_add = 0.805, 0.50, 0.036
        # Gunakan Ellipse agar lingkaran tampak bulat di rasio aspek figur
        aspek_b = (140.0) / (108.0 * (1.0 / 2.28))
        ling = patches.Ellipse(
            (cx_add, cy_add), width=2 * r_add / aspek_b * 1.15, height=2 * r_add * 1.55,
            facecolor="#EAF6F0", edgecolor="#009E73", linewidth=1.2, zorder=4,
        )
        ax_b.add_patch(ling)
        ax_b.text(cx_add, cy_add, "+", ha="center", va="center", fontsize=11.0, fontweight="bold", color="#006B4E", zorder=5)

        # Garis percabangan dari masukan x di x_split = 0.17
        x_split = 0.17
        ax_b.plot([b_in["right"][0], x_split], [0.50, 0.50], color="#333333", lw=1.05, zorder=2)
        # Cabang atas: jalur skip identitas
        y_skip = 0.74
        ax_b.plot([x_split, x_split, cx_add], [0.50, y_skip, y_skip], color="#009E73", lw=1.15, zorder=2)
        panah(ax_b, (cx_add, y_skip), (cx_add, cy_add + r_add * 1.55), warna="#009E73", lw=1.15, shrink_a=0, shrink_b=1.5)
        ax_b.text(
            0.475, y_skip + 0.055, "Jalur skip identitas (x)",
            ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#006B4E",
        )

        # Cabang bawah: jalur residual F(x)
        ax_b.plot([x_split, x_split], [0.50, 0.35], color="#333333", lw=1.05, zorder=2)
        panah(ax_b, (x_split, 0.35), b_c1["left"], warna="#333333", lw=1.05, shrink_a=0, shrink_b=2)
        panah(ax_b, b_c1["right"], b_c2["left"], warna="#333333", lw=1.05)
        ax_b.plot([b_c2["right"][0], cx_add], [0.35, 0.35], color=WARNA["single_stage"], lw=1.1, zorder=2)
        panah(ax_b, (cx_add, 0.35), (cx_add, cy_add - r_add * 1.55), warna=WARNA["single_stage"], lw=1.1, shrink_a=0, shrink_b=1.5)

        # Panah keluaran dari (+) ke y
        panah(ax_b, (cx_add + r_add / aspek_b * 1.15, cy_add), b_out["left"], warna="#333333", lw=1.05, shrink_a=1.5, shrink_b=2)

        # Catatan bawah yang menjelaskan makna inisialisasi identitas
        ax_b.text(
            0.50, 0.03,
            "Saat awal pelatihan (epoch 0): F(x) = 0 karena γ = 0, β = 0 sehingga y = x + F(x) = x (menjaga stabilitas bobot pretrained).",
            ha="center", va="center", fontsize=6.9, style="italic", color="#444444",
        )

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig3_blok_residual_mtl",
            provenansi={
                "sumber_kode": [
                    "src/single_stage/train_single_stage.py (add_cls_tower, install_weighted_bce)",
                    "configs/single_stage_mtl_c12.yaml",
                ],
                "keterangan": "Diagram vektor 1:1 dengan implementasi aktual cls_mode='extend' (Bottleneck shortcut=True, e=0.5, zero-init BN terakhir) dan BCEWithLogitsLoss berbobot pos_weight.",
            },
            dpi=600,
        )
        plt.close(fig)
        return out


def buat_figur_flowchart_jetson() -> dict[str, Path]:
    """Bangun Figur 2 (BAB IV): Flowchart konversi model dan pengujian di NVIDIA Jetson AGX Xavier."""
    with gaya_skripsi():
        fig, ax = plt.subplots(
            1, 1,
            figsize=mm_ke_inci(LEBAR_A4_MM, 120.0),
            layout="constrained",
        )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.axis("off")
        ax.set_title(
            "Alur konversi model, pembangunan engine TensorRT, dan pengujian di Jetson AGX Xavier",
            loc="left", fontsize=8.4, fontweight="bold", pad=4.0,
        )

        # ==================== ZONA 1: PC PELATIHAN (atas) ====================
        zona_pc = patches.FancyBboxPatch(
            (0.01, 0.675), 0.98, 0.305,
            boxstyle="round,pad=0,rounding_size=0.018",
            facecolor="#F4F8FC", edgecolor="#0072B2", linewidth=1.0, zorder=1,
        )
        ax.add_patch(zona_pc)
        ax.text(
            0.03, 0.952, "Zona 1: PC Pelatihan (Windows 11, RTX 3060 12 GB, PyTorch 2.11, Ultralytics 8.4)",
            ha="left", va="center", fontsize=6.9, fontweight="bold", color="#005282", zorder=2,
        )

        k_pt = gambar_kotak(
            ax, 0.028, 0.70, 0.285, 0.225,
            "Bobot PyTorch (.pt, Fold 0 Seed 0)\n"
            "• Stage 1: YOLO11n-seg (1 kelas)\n"
            "• Stage 2: MobileNetV3-Small\n"
            "• Single-Stage: YOLO11n-seg MTL",
            fc="#FFFFFF", ec="#0072B2", tc="#111111", fs=5.9, radius=0.014,
        )
        k_onnx = gambar_kotak(
            ax, 0.355, 0.70, 0.31, 0.225,
            "Ekspor ONNX (export_onnx_c12.py)\n"
            "• Opset 17, simplify = True\n"
            "• YOLO: batch tetap b1 & b16 (640)\n"
            "• Stage 2: batch 1–160 + praproses GPU",
            fc="#FFFFFF", ec="#0072B2", tc="#111111", fs=5.9, radius=0.014,
        )
        k_cek = gambar_kotak(
            ax, 0.707, 0.70, 0.265, 0.225,
            "Validasi & Pengiriman\n"
            "• Verifikasi graf (onnx.checker)\n"
            "• Kirim paket ONNX + 33 citra uji\n"
            "  Fold 0 ke Jetson via Tailscale",
            fc="#EAF3FA", ec="#0072B2", tc="#111111", fs=5.9, radius=0.014,
        )
        panah(ax, k_pt["right"], k_onnx["left"], warna="#0072B2", lw=1.05)
        panah(ax, k_onnx["right"], k_cek["left"], warna="#0072B2", lw=1.05)

        # ==================== ZONA 2: JETSON AGX XAVIER (bawah) ====================
        zona_j = patches.FancyBboxPatch(
            (0.01, 0.015), 0.98, 0.595,
            boxstyle="round,pad=0,rounding_size=0.018",
            facecolor="#FBF8F5", edgecolor=WARNA["single_stage"], linewidth=1.0, zorder=1,
        )
        ax.add_patch(zona_j)
        ax.text(
            0.97, 0.583, "Zona 2: NVIDIA Jetson AGX Xavier 32 GB (JetPack 5.1.3, TensorRT 8.5.2, MAXN)",
            ha="right", va="center", fontsize=6.7, fontweight="bold", color="#9B3C00", zorder=2,
        )

        # Tahap 1 di Jetson: Kompilasi Engine TensorRT
        k_trt = gambar_kotak(
            ax, 0.028, 0.365, 0.33, 0.185,
            "Kompilasi Engine TensorRT\n"
            "(build_engines.sh, trtexec)\n"
            "• Workspace 2 GB; FP32 & FP16 (--fp16)\n"
            "• stage1_b1, stage2_pre_dyn, single_b1",
            fc="#FFF0E6", ec=WARNA["single_stage"], tc="#111111", fs=5.9, radius=0.014,
        )

        # Panah transisi Zona 1 -> Zona 2 (lewat koridor y=0.642, tidak menabrak header Zona 2)
        y_kor = 0.642
        ax.plot(
            [k_cek["bottom"][0], k_cek["bottom"][0], k_trt["top"][0]],
            [k_cek["bottom"][1], y_kor, y_kor],
            color="#333333", lw=1.05, zorder=4,
        )
        panah(ax, (k_trt["top"][0], y_kor), k_trt["top"], warna="#333333", lw=1.05, shrink_a=0, shrink_b=2)
        ax.text(
            0.52, y_kor, "SSH / SCP (Tailscale)",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color="#333333",
            bbox={"facecolor": "#FFFFFF", "edgecolor": "#CCCCCC", "linewidth": 0.5, "pad": 1.4}, zorder=5,
        )

        # Kotak ringkas perbedaan pipeline inferensi di bawah k_trt
        k_ars = gambar_kotak(
            ax, 0.028, 0.20, 0.33, 0.135,
            "Alur Inferensi per Citra (batch 1):\n"
            "• Two-Stage: S1 → NMS/Mask → Crop → S2\n"
            "• Single-Stage: Model MTL → NMS/Mask",
            fc="#EEF3F8", ec="#0072B2", tc="#111111", fs=5.8, radius=0.014,
        )

        # Dua jalur pengujian paralel di kanan k_trt
        k_gpu = gambar_kotak(
            ax, 0.415, 0.425, 0.557, 0.125,
            "Jalur A: Benchmark Komputasi GPU Model Saja (trtexec, 3 sesi)\n"
            "Mengukur latensi murni GPU pada FP32 vs. FP16:\n"
            "Stage 1 (b1), Stage 2 (b80), dan Single-Stage (b1)",
            fc="#FFFFFF", ec="#555555", tc="#111111", fs=5.9, radius=0.014,
        )
        k_e2e = gambar_kotak(
            ax, 0.415, 0.20, 0.557, 0.195,
            "Jalur B: Pipeline End-to-End (e2e_bench.py, 33 citra uji Fold 0)\n"
            "• Warm-up 20 iterasi → latensi 6 tahap (median 5 ulangan/citra)\n"
            "• Uji kontinu 60 s (FP32 & FP16) + uji termal 10 menit (FP16)\n"
            "• Sensor paralel: tegrastats 500 ms (daya INA3221, suhu GPU) + RSS",
            fc="#FFFFFF", ec=WARNA["single_stage"], tc="#111111", fs=5.9, radius=0.014,
        )

        # Percabangan dari k_trt ke Jalur A & Jalur B
        x_brc = 0.386
        ax.plot([k_trt["right"][0], x_brc], [0.457, 0.457], color="#333333", lw=1.05, zorder=4)
        ax.plot([x_brc, x_brc], [0.315, 0.487], color="#333333", lw=1.05, zorder=4)
        panah(ax, (x_brc, 0.487), k_gpu["left"], warna="#555555", lw=1.05, shrink_a=0, shrink_b=2)
        panah(ax, (x_brc, 0.315), (k_e2e["left"][0], 0.315), warna=WARNA["single_stage"], lw=1.1, shrink_a=0, shrink_b=2)

        # Panah putus-putus dari k_ars ke Jalur B
        panah(ax, k_ars["right"], (k_e2e["left"][0], k_ars["right"][1]), warna="#0072B2", lw=0.95, ls="--", shrink_a=2, shrink_b=2)

        # Kotak Output Akhir (bawah penuh di Zona 2)
        k_out = gambar_kotak(
            ax, 0.028, 0.035, 0.944, 0.125,
            "Keluaran Evaluasi dan Penilaian Kriteria Sistem (Hard Constraint)\n"
            "• Efisiensi edge: latensi rata-rata & p95 (ms), FPS, daya (W), energi total & dinamis (mJ), suhu GPU (°C), RAM RSS (GB)\n"
            "• Validasi akurasi & statistik: verifikasi e2e macro-F1 (degradasi FP16 ≤ 0,003) + Wilcoxon signed-rank latensi (α = 0,05)",
            fc="#EAF6F0", ec="#009E73", tc="#004D38", fs=5.8, bold=False, lw=1.1, radius=0.014,
        )

        # Panah dari Jalur B ke Output Akhir
        panah(ax, k_e2e["bottom"], (k_e2e["bottom"][0], k_out["top"][1]), warna="#009E73", lw=1.15, shrink_a=2, shrink_b=2)

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig4_flowchart_deployment_jetson",
            provenansi={
                "sumber_kode": [
                    "src/export/export_onnx_c12.py",
                    "jetson/build_engines.sh",
                    "jetson/e2e_bench.py",
                ],
                "keterangan": "Flowchart vektor alur konversi PyTorch -> ONNX (opset 17) -> TensorRT (FP32/FP16) dan protokol benchmark di Jetson AGX Xavier.",
            },
            dpi=600,
        )
        plt.close(fig)
        return out


if __name__ == "__main__":
    out1 = buat_figur_blok_residual_mtl()
    print("Selesai figur 1:", out1["png"])
    out2 = buat_figur_flowchart_jetson()
    print("Selesai figur 2:", out2["png"])
