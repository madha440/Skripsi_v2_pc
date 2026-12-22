"""Batch 2: Figur dataset dan metodologi (BAB II & BAB III).

Menghasilkan tiga figur dari citra dan anotasi poligon asli Chula RBC-12 (12 kelas):
1. fig2_galeri_12kelas_chula.{png,svg}
   Grid 3x4 contoh crop seragam (96 x 96 px) dari ke-12 kelas morfologi sel darah merah.
2. fig3_alur_crop_tetap_96_224.{png,svg}
   Alur crop jendela tetap 96 x 96 px -> perbesaran seragam 224 x 224 px pada Stage 2,
   menunjukkan bagaimana ukuran relatif Microcyte vs Macrocyte dipertahankan.
3. fig3_efek_augmentasi_scale.{png,svg}
   Efek augmentasi skala bawaan Ultralytics (scale = 0,5) dibanding B1 (scale = 0,0)
   terhadap ukuran piksel Microcyte dan Macrocyte pada citra yang sama.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from style_skripsi import (
    LEBAR_A4_MM,
    WARNA,
    fmt_id,
    gaya_skripsi,
    mm_ke_inci,
    simpan_figur,
)

DIR_DATA = ROOT / "data" / "chula_v8"
DIR_OUT = ROOT / "results" / "figures" / "skripsi_v2"

# Urutan populasi dari terbanyak ke tersedikit (sesuai Tabel 3.4 & penelitian.md)
URUTAN_KELAS = [
    ("Normal", 4915, "Bikonkaf, pallor ~1/3"),
    ("Spherocyte", 1939, "Bulat pekat, tanpa pallor"),
    ("Stomatocyte", 1614, "Pallor berbentuk celah"),
    ("Ovalocyte", 1607, "Lonjong ringan"),
    ("Target", 1479, "Titik gelap di tengah pallor"),
    ("Eliptocyte", 989, "Sangat memanjang / elips"),
    ("Hypochromia", 391, "Pallor pucat melebar >1/2"),
    ("Schistocyte", 355, "Fragmen tidak beraturan"),
    ("Burr", 332, "Tonjolan tepi merata"),
    ("Microcyte", 184, "Diameter lebih kecil"),
    ("Macrocyte", 167, "Diameter lebih besar"),
    ("Teardrop", 118, "Salah satu ujung meruncing"),
]


def muat_semua_citra_dan_sel():
    """Muat daftar citra dan semua anotasi sel dari data/chula_v8/{train,valid,test}."""
    meta = yaml.safe_load((DIR_DATA / "data.yaml").read_text(encoding="utf-8"))
    nama_kelas = meta["names"]

    daftar_citra: list[dict] = []
    sel_per_kelas: dict[str, list[dict]] = {n: [] for n in nama_kelas}

    for split in ("test", "valid", "train"):
        img_dir = DIR_DATA / split / "images"
        lbl_dir = DIR_DATA / split / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.glob("*.jpg")):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                continue
            with Image.open(img_path) as im:
                wd, ht = im.size
            sel_citra = []
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                p = ln.split()
                if len(p) < 7:
                    continue
                cid = int(p[0])
                if cid >= len(nama_kelas):
                    continue
                xs = np.array(p[1::2], dtype=float) * wd
                ys = np.array(p[2::2], dtype=float) * ht
                x1, x2 = float(xs.min()), float(xs.max())
                y1, y2 = float(ys.min()), float(ys.max())
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                bw, bh = x2 - x1, y2 - y1
                rec = {
                    "img_path": img_path,
                    "split": split,
                    "wd": wd,
                    "ht": ht,
                    "kelas": nama_kelas[cid],
                    "cx": cx,
                    "cy": cy,
                    "bw": bw,
                    "bh": bh,
                    "diam": float(np.sqrt(bw * bh)),
                    "bbox": (x1, y1, x2, y2),
                    "poly": np.stack([xs, ys], axis=1),
                }
                sel_citra.append(rec)

            # Hitung jarak ke sel tetangga terdekat pada citra yang sama (untuk memilih contoh yang terisolasi)
            if sel_citra:
                pusat = np.array([[s["cx"], s["cy"]] for s in sel_citra])
                for i, s in enumerate(sel_citra):
                    if len(sel_citra) > 1:
                        d = np.linalg.norm(pusat - pusat[i], axis=1)
                        d[i] = 1e9
                        s["jarak_tetangga"] = float(d.min())
                    else:
                        s["jarak_tetangga"] = 999.0
                    sel_per_kelas[s["kelas"]].append(s)

            daftar_citra.append({"img_path": img_path, "split": split, "wd": wd, "ht": ht, "sel": sel_citra})

    return daftar_citra, sel_per_kelas


def crop_tetap(img_rgb: np.ndarray, cx: float, cy: float, jendela: int = 96) -> np.ndarray:
    """Ambil crop jendela tetap jendela x jendela dengan padding hitam di tepi (identik dengan train_stage2.py)."""
    pad = jendela // 2 + 2
    padded = np.pad(img_rgb, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0)
    x0 = int(round(cx)) + pad - jendela // 2
    y0 = int(round(cy)) + pad - jendela // 2
    return padded[y0 : y0 + jendela, x0 : x0 + jendela].copy()


def crop_bersih_dari_letterbox(img_rgb: np.ndarray, cx: float, cy: float, jendela: int = 112) -> bool:
    """Pastikan jendela crop di sekitar sel tidak menyentuh pita hitam letterbox atas/bawah."""
    h, w = img_rgb.shape[:2]
    half = jendela // 2
    x1, x2 = int(round(cx)) - half, int(round(cx)) + half
    y1, y2 = int(round(cy)) - half, int(round(cy)) + half
    if x1 < 4 or y1 < 4 or x2 > w - 4 or y2 > h - 4:
        return False
    patch = img_rgb[y1:y2, x1:x2]
    # Citra apusan darah memiliki latar terang; pita hitam letterbox memiliki intensitas sangat rendah
    fraksi_gelap = float((patch.mean(axis=2) < 25).mean())
    return fraksi_gelap < 0.002


def pilih_contoh_kelas(kandidat: list[dict], nama_kelas: str) -> dict:
    """Pilih satu sel representatif: bebas pita hitam letterbox, dekat diameter target kelas, dan terisolasi."""
    cache_img: dict[Path, np.ndarray] = {}

    def get_img(p: Path) -> np.ndarray:
        if p not in cache_img:
            cache_img[p] = np.asarray(Image.open(p).convert("RGB"))
        return cache_img[p]

    interior = [
        s for s in kandidat
        if 70 <= s["cx"] <= s["wd"] - 70 and 140 <= s["cy"] <= s["ht"] - 140
    ]
    bersih = [s for s in interior if crop_bersih_dari_letterbox(get_img(s["img_path"]), s["cx"], s["cy"], 104)]
    pool = bersih if bersih else (interior if interior else kandidat)
    diams = np.array([s["diam"] for s in pool])
    if nama_kelas == "Microcyte":
        target_d = float(np.percentile(diams, 25))
    elif nama_kelas == "Macrocyte":
        target_d = float(np.percentile(diams, 80))
    else:
        target_d = float(np.median(diams))

    def skor(s: dict) -> float:
        dev_rel = abs(s["diam"] - target_d) / max(target_d, 1.0)
        iso = min(s["jarak_tetangga"], 85.0) / 85.0
        bonus = 0.0
        if nama_kelas == "Burr":
            # Pilih Burr yang lebih bulat dan bergerigi (rasio aspek dekat 1, banyak titik poligon)
            aspek = max(s["bw"], s["bh"]) / max(min(s["bw"], s["bh"]), 1.0)
            bonus = -0.5 * (aspek - 1.0) + min(len(s["poly"]), 40) / 80.0
        return iso - 1.4 * dev_rel + bonus

    return max(pool, key=skor)


def buat_figur_galeri_12kelas(sel_per_kelas: dict[str, list[dict]]) -> dict[str, Path]:
    """Bangun Figur 1 (BAB II): Galeri 12 kelas morfologi Chula RBC-12."""
    sampel_terpilih: list[tuple[str, int, str, dict]] = []
    for nama, jumlah, ciri in URUTAN_KELAS:
        s = pilih_contoh_kelas(sel_per_kelas[nama], nama)
        sampel_terpilih.append((nama, jumlah, ciri, s))

    with gaya_skripsi():
        fig, axes = plt.subplots(
            3, 4,
            figsize=mm_ke_inci(LEBAR_A4_MM, 114.0),
            layout="constrained",
        )
        fig.suptitle(
            "Contoh morfologi 12 kelas sel darah merah Chula RBC-12\n(potongan jendela seragam 96 × 96 px)",
            fontsize=8.8,
            fontweight="bold",
        )

        provenansi_sel = {}
        for idx, (ax, (nama, jumlah, ciri, s)) in enumerate(zip(axes.flat, sampel_terpilih)):
            img_rgb = np.asarray(Image.open(s["img_path"]).convert("RGB"))
            crop = crop_tetap(img_rgb, s["cx"], s["cy"], jendela=96)
            ax.imshow(crop, interpolation="nearest")

            # Kontur poligon sangat halus hanya untuk menandai sel target di tengah jendela
            poly_lokal = s["poly"] - np.array([s["cx"] - 48.0, s["cy"] - 48.0])
            ax.plot(
                np.append(poly_lokal[:, 0], poly_lokal[0, 0]),
                np.append(poly_lokal[:, 1], poly_lokal[0, 1]),
                color="#0072B2", linewidth=0.9, linestyle="--", alpha=0.85,
            )

            # Batang skala 30 px di panel pertama sebagai acuan seragam semua panel
            if idx == 0:
                ax.plot([60, 90], [88, 88], color="#111111", linewidth=2.0)
                ax.text(
                    75, 84, "30 px",
                    ha="center", va="bottom", fontsize=6.6, fontweight="bold",
                    color="#111111",
                    bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.78, "pad": 0.6},
                )

            ax.set_title(f"{nama} (n = {fmt_id(jumlah, 0)})", fontsize=8.0, fontweight="bold", pad=3.0)
            ax.set_xlabel(ciri, fontsize=6.8, labelpad=2.5, color="#333333")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#888888")
                sp.set_linewidth(0.6)

            provenansi_sel[nama] = {
                "citra": s["img_path"].name,
                "split": s["split"],
                "diameter_px": round(s["diam"], 1),
            }

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig2_galeri_12kelas_chula",
            provenansi={
                "sumber_data": "data/chula_v8/{train,valid,test}",
                "transformasi": [
                    "Crop jendela tetap 96 x 96 px berpusat pada bounding box poligon GT tanpa perubahan skala.",
                    "Garis putus-putus biru menandai poligon anotasi sel target; seluruh panel berbagi skala piksel identik.",
                ],
                "sampel_terpilih": provenansi_sel,
            },
            dpi=400,
        )
        plt.close(fig)
        return out


def cari_citra_micro_macro(daftar_citra: list[dict]) -> tuple[dict, dict, dict]:
    """Cari satu citra yang memuat Microcyte kecil dan Macrocyte besar yang sama-sama bebas pita hitam letterbox."""
    terbaik = None
    skor_terbaik = -1e9
    for rec in daftar_citra:
        kandidat_mi = [
            s for s in rec["sel"]
            if s["kelas"] == "Microcyte" and 75 <= s["cx"] <= rec["wd"] - 75 and 155 <= s["cy"] <= rec["ht"] - 155
        ]
        kandidat_ma = [
            s for s in rec["sel"]
            if s["kelas"] == "Macrocyte" and 75 <= s["cx"] <= rec["wd"] - 75 and 155 <= s["cy"] <= rec["ht"] - 155
        ]
        if not kandidat_mi or not kandidat_ma:
            continue
        img_rgb = np.asarray(Image.open(rec["img_path"]).convert("RGB"))
        micros = [s for s in kandidat_mi if crop_bersih_dari_letterbox(img_rgb, s["cx"], s["cy"], 124)]
        macros = [s for s in kandidat_ma if crop_bersih_dari_letterbox(img_rgb, s["cx"], s["cy"], 204)]
        if not micros or not macros:
            continue
        for mi in micros:
            for ma in macros:
                rasio = ma["diam"] / max(mi["diam"], 1.0)
                jarak_keduanya = np.hypot(ma["cx"] - mi["cx"], ma["cy"] - mi["cy"])
                if jarak_keduanya < 115:
                    continue
                skor = rasio * 2.0 + min(mi["jarak_tetangga"], 70) / 70.0 + min(ma["jarak_tetangga"], 70) / 70.0
                if skor > skor_terbaik:
                    skor_terbaik = skor
                    terbaik = (rec, mi, ma)
    if terbaik is None:
        raise RuntimeError("Tidak ditemukan citra yang memuat Microcyte dan Macrocyte sekaligus.")
    return terbaik


def buat_figur_alur_crop(daftar_citra: list[dict]) -> dict[str, Path]:
    """Bangun Figur 2 (BAB III): Alur crop jendela tetap 96 x 96 px -> 224 x 224 px."""
    rec, mi, ma = cari_citra_micro_macro(daftar_citra)
    img_rgb = np.asarray(Image.open(rec["img_path"]).convert("RGB"))
    crop_mi_96 = crop_tetap(img_rgb, mi["cx"], mi["cy"], 96)
    crop_ma_96 = crop_tetap(img_rgb, ma["cx"], ma["cy"], 96)
    crop_mi_224 = cv2.resize(crop_mi_96, (224, 224), interpolation=cv2.INTER_LINEAR)
    crop_ma_224 = cv2.resize(crop_ma_96, (224, 224), interpolation=cv2.INTER_LINEAR)

    with gaya_skripsi():
        fig = plt.figure(figsize=mm_ke_inci(LEBAR_A4_MM, 76.0))
        y_mid = 0.48
        y_hdr = 0.865

        # Tahap 1: Citra penuh 640x640 (terpusat di y_mid = 0.48)
        ax1 = fig.add_axes([0.02, 0.15, 0.30, 0.66])
        ax1.imshow(img_rgb)
        for sel, warna, label_s in [
            (mi, WARNA["two_stage"], "Microcyte"),
            (ma, WARNA["single_stage"], "Macrocyte"),
        ]:
            x1, y1, x2, y2 = sel["bbox"]
            # Kotak jendela tetap 96x96 px
            ax1.add_patch(patches.Rectangle(
                (sel["cx"] - 48, sel["cy"] - 48), 96, 96,
                fill=False, edgecolor=warna, linewidth=1.3, linestyle="--",
            ))
            # Bounding box Stage 1 / GT
            ax1.add_patch(patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, edgecolor=warna, linewidth=1.1,
            ))
            y_teks = sel["cy"] - 56 if sel["cy"] > 90 else sel["cy"] + 58
            ax1.text(
                sel["cx"], y_teks, label_s,
                ha="center", va="center", fontsize=6.8, fontweight="bold",
                color="#FFFFFF",
                bbox={"facecolor": warna, "edgecolor": "none", "pad": 1.2, "alpha": 0.92},
            )
        ax1.set_xticks([])
        ax1.set_yticks([])
        for sp in ax1.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#444444")
        fig.text(0.17, y_hdr, "(1) Citra 640 × 640 px\n+ deteksi Stage 1", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

        # Tahap 2: Crop tetap 96x96 px (simetris di atas & bawah y_mid = 0.48)
        h2, gap2 = 0.28, 0.06
        ax2_top = fig.add_axes([0.38, y_mid + gap2 / 2.0, 0.14, h2])
        ax2_bot = fig.add_axes([0.38, y_mid - gap2 / 2.0 - h2, 0.14, h2])
        for ax_c, cr, sel, warna, tag in [
            (ax2_top, crop_mi_96, mi, WARNA["two_stage"], f"Ø ≈ {fmt_id(mi['diam'], 0)} px"),
            (ax2_bot, crop_ma_96, ma, WARNA["single_stage"], f"Ø ≈ {fmt_id(ma['diam'], 0)} px"),
        ]:
            ax_c.imshow(cr, interpolation="nearest")
            ax_c.set_xticks([])
            ax_c.set_yticks([])
            for sp in ax_c.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(warna)
                sp.set_linewidth(1.3)
            ax_c.text(
                48, 91, tag, ha="center", va="bottom", fontsize=6.6, fontweight="bold",
                color="#111111",
                bbox={"facecolor": "#FFFFFF", "edgecolor": warna, "linewidth": 0.5, "alpha": 0.88, "pad": 0.8},
            )
        fig.text(0.45, y_hdr, "(2) Crop tetap\n96 × 96 px", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        fig.text(0.45, 0.055, "Jitter latih ±15%\n(padding hitam di tepi)", ha="center", va="center", fontsize=6.8, color="#444444")

        # Tahap 3: Resize seragam 224x224 px (simetris di atas & bawah y_mid = 0.48)
        h3, gap3 = 0.32, 0.04
        ax3_top = fig.add_axes([0.585, y_mid + gap3 / 2.0, 0.175, h3])
        ax3_bot = fig.add_axes([0.585, y_mid - gap3 / 2.0 - h3, 0.175, h3])
        for ax_c, cr, warna, tag in [
            (ax3_top, crop_mi_224, WARNA["two_stage"], "Skala kecil terjaga"),
            (ax3_bot, crop_ma_224, WARNA["single_stage"], "Skala besar terjaga"),
        ]:
            ax_c.imshow(cr, interpolation="bilinear")
            ax_c.set_xticks([])
            ax_c.set_yticks([])
            for sp in ax_c.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(warna)
                sp.set_linewidth(1.3)
            ax_c.text(
                112, 214, tag, ha="center", va="bottom", fontsize=6.4, fontweight="bold",
                color="#111111",
                bbox={"facecolor": "#FFFFFF", "edgecolor": warna, "linewidth": 0.5, "alpha": 0.88, "pad": 0.8},
            )
        fig.text(0.672, y_hdr, "(3) Resize seragam\n224 × 224 px", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
        fig.text(0.672, 0.055, "Faktor perbesaran tetap\n(2,33× untuk semua sel)", ha="center", va="center", fontsize=6.8, color="#444444")

        # Tahap 4: Kotak MobileNetV3-Small -> Prediksi 12 kelas (terpusat di y_mid = 0.48, jarak antar blok seragam)
        ax4 = fig.add_axes([0.815, 0.14, 0.17, 0.68])
        ax4.set_xlim(0.0, 1.0)
        ax4.set_ylim(0.0, 1.0)
        ax4.axis("off")
        pad_box = 0.02
        kotak_norm = patches.FancyBboxPatch(
            (0.06, 0.72), 0.88, 0.22, boxstyle=f"round,pad={pad_box}",
            facecolor="#F3F6FA", edgecolor="#0072B2", linewidth=1.0,
        )
        kotak_mnv = patches.FancyBboxPatch(
            (0.06, 0.39), 0.88, 0.22, boxstyle=f"round,pad={pad_box}",
            facecolor="#0072B2", edgecolor="#004C7A", linewidth=1.0,
        )
        kotak_out = patches.FancyBboxPatch(
            (0.06, 0.06), 0.88, 0.22, boxstyle=f"round,pad={pad_box}",
            facecolor="#EAF6F0", edgecolor="#009E73", linewidth=1.0,
        )
        ax4.add_patch(kotak_norm)
        ax4.add_patch(kotak_mnv)
        ax4.add_patch(kotak_out)
        ax4.text(0.50, 0.83, "Normalisasi\nImageNet\n(RGB, μ & σ)", ha="center", va="center", fontsize=6.9, color="#111111")
        ax4.text(0.50, 0.50, "MobileNetV3-\nSmall\n(Stage 2)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#FFFFFF")
        ax4.text(0.50, 0.17, "Softmax\n12 kelas", ha="center", va="center", fontsize=7.3, fontweight="bold", color="#006B4E")
        # Panah vertikal tepat di celah bersih antara blok (0.70->0.63 dan 0.37->0.30)
        ax4.annotate("", xy=(0.50, 0.635), xytext=(0.50, 0.695), arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": "#333333", "mutation_scale": 9})
        ax4.annotate("", xy=(0.50, 0.305), xytext=(0.50, 0.365), arrowprops={"arrowstyle": "-|>", "lw": 1.1, "color": "#333333", "mutation_scale": 9})
        fig.text(0.90, y_hdr, "(4) Klasifikasi\nStage 2", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

        # Panah antar tahap (koordinat figur, semua pada y_mid = 0.48)
        for x_awal, x_akhir in [(0.328, 0.372), (0.528, 0.577), (0.768, 0.812)]:
            fig.add_artist(patches.FancyArrowPatch(
                (x_awal, y_mid), (x_akhir, y_mid),
                transform=fig.transFigure,
                arrowstyle="-|>", mutation_scale=11,
                linewidth=1.2, color="#333333",
            ))

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig3_alur_crop_tetap_96_224",
            provenansi={
                "sumber_data": str(rec["img_path"].relative_to(ROOT)),
                "transformasi": [
                    "Crop jendela tetap 96 x 96 px (train_stage2.py) diikuti resize bilinear seragam ke 224 x 224 px (faktor 2,33x).",
                ],
                "sel_contoh": {
                    "Microcyte_diam_px": round(mi["diam"], 1),
                    "Macrocyte_diam_px": round(ma["diam"], 1),
                },
            },
            dpi=400,
        )
        plt.close(fig)
        return out


def transformasi_skala_pusat(img_rgb: np.ndarray, faktor: float, cx: float, cy: float) -> tuple[np.ndarray, float, float]:
    """Terapkan penskalaan (mirip random perspective scale di Ultralytics) berpusat di citra 640x640 dengan padding abu-abu 114."""
    h, w = img_rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, faktor)
    out = cv2.warpAffine(img_rgb, M, (w, h), borderValue=(114, 114, 114))
    nx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
    ny = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
    return out, float(nx), float(ny)


def buat_figur_augmentasi_scale(daftar_citra: list[dict]) -> dict[str, Path]:
    """Bangun Figur 3 (BAB III): Efek augmentasi scale=0,5 (bawaan) vs scale=0,0 (B1)."""
    rec, mi, ma = cari_citra_micro_macro(daftar_citra)
    img_rgb = np.asarray(Image.open(rec["img_path"]).convert("RGB"))

    # Simulasi transformasi skala ekstrem yang valid pada default Ultralytics scale=0.5 (rentang 0,5x - 1,5x):
    # (1) Citra asli (1,0x): Microcyte (~diam_mi) vs Macrocyte (~diam_ma)
    # (2) Bawaan scale=0,5: contoh zoom-in 1,45x pada Microcyte dan zoom-out 0,55x pada Macrocyte -> ukuran tertukar!
    # (3) B1 (scale=0,0): flip horizontal + rotasi/translasi tanpa perubahan skala (1,0x) -> ukuran tetap konsisten!
    f_zoom_in = 1.45
    f_zoom_out = 0.55

    # Potongan jendela 120x120 px berpusat pada masing-masing sel agar perbedaan ukuran piksel terlihat jelas 1:1
    win = 112
    # Panel A: Asli (1,0x)
    c_mi_asli = crop_tetap(img_rgb, mi["cx"], mi["cy"], win)
    c_ma_asli = crop_tetap(img_rgb, ma["cx"], ma["cy"], win)

    # Panel B: Setelah augmentasi scale=0,5
    # Zoom-in 1,45x pada lingkungan Microcyte (ukuran piksel membesar 1,45x, lalu dilihat pada jendela 112x112 px yang sama)
    besar_mi = cv2.resize(c_mi_asli, None, fx=f_zoom_in, fy=f_zoom_in, interpolation=cv2.INTER_LINEAR)
    h1, w1 = besar_mi.shape[:2]
    c_mi_aug = besar_mi[(h1 - win) // 2 : (h1 - win) // 2 + win, (w1 - win) // 2 : (w1 - win) // 2 + win]

    # Zoom-out 0,55x pada lingkungan Macrocyte (ukuran piksel mengecil 0,55x, diberi border abu-abu Ultralytics 114 jika keluar)
    c_ma_luas = crop_tetap(img_rgb, ma["cx"], ma["cy"], int(round(win / f_zoom_out)))
    c_ma_aug = cv2.resize(c_ma_luas, (win, win), interpolation=cv2.INTER_AREA)

    # Panel C: B1 (scale=0,0) -> hanya flip/translasi ringan tanpa ubah skala
    c_mi_b1 = np.fliplr(crop_tetap(img_rgb, mi["cx"] + 6, mi["cy"] - 5, win))
    c_ma_b1 = np.flipud(crop_tetap(img_rgb, ma["cx"] - 6, ma["cy"] + 5, win))

    d_mi = mi["diam"]
    d_ma = ma["diam"]
    d_mi_aug = d_mi * f_zoom_in
    d_ma_aug = d_ma * f_zoom_out

    with gaya_skripsi():
        fig, axes = plt.subplots(
            2, 3,
            figsize=mm_ke_inci(LEBAR_A4_MM, 96.0),
            layout="constrained",
        )
        fig.suptitle(
            "Dampak augmentasi skala terhadap ciri ukuran sel pada jendela tampilan seragam (112 × 112 px)",
            fontsize=8.9,
            fontweight="bold",
        )

        kolom_info = [
            ("(a) Citra asli\n(skala 1,00×)", c_mi_asli, c_ma_asli, d_mi, d_ma, "#444444"),
            ("(b) Bawaan Ultralytics\n(scale = 0,5: 0,5×–1,5×)", c_mi_aug, c_ma_aug, d_mi_aug, d_ma_aug, WARNA["single_stage"]),
            ("(c) Konfigurasi B1\n(scale = 0,0: skala tetap 1,00×)", c_mi_b1, c_ma_b1, d_mi, d_ma, WARNA["b1"]),
        ]

        sublabel_b = [
            f"Zoom 1,45× → Ø ≈ {fmt_id(d_mi_aug, 0)} px\n(menyerupai Normal/Macrocyte)",
            f"Zoom 0,55× → Ø ≈ {fmt_id(d_ma_aug, 0)} px\n(menyerupai Microcyte)",
        ]

        for col, (judul_kol, img_mi, img_ma, diam_top, diam_bot, warna_bingkai) in enumerate(kolom_info):
            for row, (im_sel, nama_gt, diam_val) in enumerate([
                (img_mi, "Label GT: Microcyte", diam_top),
                (img_ma, "Label GT: Macrocyte", diam_bot),
            ]):
                ax = axes[row, col]
                ax.imshow(im_sel, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor(warna_bingkai)
                    sp.set_linewidth(1.3 if col > 0 else 0.9)

                # Garis pengukur diameter horizontal di bawah sel (pusat x=56)
                y_bar = 102
                ax.plot(
                    [56 - diam_val / 2.0, 56 + diam_val / 2.0], [y_bar, y_bar],
                    color="#111111", linewidth=2.0,
                )
                ax.plot([56 - diam_val / 2.0, 56 - diam_val / 2.0], [y_bar - 3, y_bar + 3], color="#111111", linewidth=1.2)
                ax.plot([56 + diam_val / 2.0, 56 + diam_val / 2.0], [y_bar - 3, y_bar + 3], color="#111111", linewidth=1.2)

                if col == 0:
                    ax.set_ylabel(nama_gt, fontsize=8.0, fontweight="bold")
                    teks_bawah = f"Ø asli ≈ {fmt_id(diam_val, 0)} px"
                elif col == 1:
                    teks_bawah = sublabel_b[row]
                else:
                    teks_bawah = f"Flip + geser → Ø ≈ {fmt_id(diam_val, 0)} px\n(ciri ukuran tetap utuh)"

                ax.set_xlabel(teks_bawah, fontsize=7.0, labelpad=3.0, color="#111111" if col != 1 else "#9B2C00")

                if row == 0:
                    ax.set_title(judul_kol, fontsize=8.0, fontweight="bold", pad=4.0)

        out = simpan_figur(
            fig,
            DIR_OUT,
            "fig3_efek_augmentasi_scale",
            provenansi={
                "sumber_data": str(rec["img_path"].relative_to(ROOT)),
                "transformasi": [
                    "Panel (a): potongan asli 112 x 112 px berpusat pada Microcyte dan Macrocyte.",
                    "Panel (b): simulasi faktor skala dalam rentang default Ultralytics scale=0,5 (1,45x pada Microcyte; 0,55x pada Macrocyte) pada jendela 112 x 112 px yang sama.",
                    "Panel (c): augmentasi B1 (scale=0,0) hanya flip dan translasi ringan tanpa distorsi skala.",
                ],
                "diameter_px": {
                    "Microcyte_asli": round(d_mi, 1),
                    "Macrocyte_asli": round(d_ma, 1),
                    "Microcyte_zoom_145x": round(d_mi_aug, 1),
                    "Macrocyte_zoom_055x": round(d_ma_aug, 1),
                },
            },
            dpi=400,
        )
        plt.close(fig)
        return out


if __name__ == "__main__":
    daftar_citra, sel_per_kelas = muat_semua_citra_dan_sel()
    print(f"Total citra dimuat: {len(daftar_citra)}")
    out1 = buat_figur_galeri_12kelas(sel_per_kelas)
    print("Selesai figur 1:", out1["png"])
    out2 = buat_figur_alur_crop(daftar_citra)
    print("Selesai figur 2:", out2["png"])
    out3 = buat_figur_augmentasi_scale(daftar_citra)
    print("Selesai figur 3:", out3["png"])
