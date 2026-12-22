"""Gaya visual bersama untuk figur skripsi (Pedoman DIKE 2025 + scientific-visualization).

Standar utama:
- Lebar area cetak A4 (margin kiri 4 cm, kanan 3 cm) = 140 mm (5,51 inci).
- Tipografi: Times New Roman (fallback DejaVu Serif) agar serasi dengan naskah Word.
- Palet: Okabe-Ito ramah buta warna + pembeda redundan (gaya garis, marker, arsiran).
- Pemisah desimal koma dan pemisah ribuan titik sesuai ejaan Indonesia / DIKE 2025.
- Ekspor 300 DPI PNG (latar putih opak) + SVG vektor + berkas manifest provenansi JSON.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Lebar teks A4 DIKE 2025: 210 - 40 - 30 = 140 mm
LEBAR_A4_MM = 140.0
MM_PER_INCI = 25.4

# Palet Okabe-Ito (Wong 2011; kontras tinggi di atas latar putih)
WARNA = {
    "two_stage": "#0072B2",      # Biru (kontras > 5:1)
    "single_stage": "#D55E00",   # Merah-oranye / vermillion (kontras > 3,8:1)
    "b1": "#009E73",             # Hijau kebiruan
    "aksen_ungu": "#CC79A7",     # Ungu kemerahan
    "aksen_oranye": "#E69F00",   # Oranye
    "aksen_biru_muda": "#56B4E9",# Biru langit
    "abu_gelap": "#333333",
    "abu_sedang": "#666666",
    "abu_muda": "#CCCCCC",
    "batas": "#8B1E3F",          # Merah marun untuk garis ambang hard constraint
}

# Palet tahapan pipeline (6 tahap, ramah buta warna + dibedakan juga dengan arsiran)
WARNA_TAHAP = {
    "pre": "#999999",
    "s1": "#0072B2",
    "nms": "#56B4E9",
    "mask": "#009E73",
    "crop": "#E69F00",
    "s2": "#D55E00",
}

ARSIR_TAHAP = {
    "pre": "",
    "s1": "",
    "nms": "///",
    "mask": "...",
    "crop": "xxx",
    "s2": "\\\\\\",
}


def mm_ke_inci(lebar_mm: float, tinggi_mm: float) -> tuple[float, float]:
    """Konversi ukuran milimeter ke inci untuk figsize Matplotlib."""
    return (lebar_mm / MM_PER_INCI, tinggi_mm / MM_PER_INCI)


def fmt_id(nilai: float, desimal: int = 1) -> str:
    """Format angka dengan pemisah ribuan titik dan pemisah desimal koma."""
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "_").replace(".", ",").replace("_", ".")


def formatter_koma(desimal: int = 1) -> FuncFormatter:
    """Formatter sumbu Matplotlib dengan desimal koma."""
    def _fmt(x: float, _pos: int) -> str:
        if desimal == 0:
            return fmt_id(x, 0)
        if abs(x - round(x)) < 1e-9 and desimal == 1:
            return fmt_id(x, 0)
        return fmt_id(x, desimal)
    return FuncFormatter(_fmt)


@contextmanager
def gaya_skripsi():
    """Konteks gaya Matplotlib terisolasi untuk seluruh figur skripsi."""
    rc = {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.8,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 0.95,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.75,
        "axes.grid": True,
        "grid.color": "#E0E0E0",
        "grid.linestyle": "-",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "#FFFFFF",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
    with mpl.rc_context(rc):
        yield


def label_panel(ax: mpl.axes.Axes, huruf: str, x: float = -0.10, y: float = 1.06) -> None:
    """Tambahkan penanda panel (a), (b), ... secara konsisten."""
    ax.text(
        x, y, f"({huruf})",
        transform=ax.transAxes,
        fontsize=9.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def simpan_figur(
    fig: mpl.figure.Figure,
    dir_keluaran: Path,
    nama_dasar: str,
    provenansi: dict[str, Any],
    dpi: int = 600,
) -> dict[str, Path]:
    """Simpan figur sebagai PNG 300 DPI (opak) + SVG + manifest provenansi JSON."""
    dir_keluaran.mkdir(parents=True, exist_ok=True)
    path_png = dir_keluaran / f"{nama_dasar}.png"
    path_svg = dir_keluaran / f"{nama_dasar}.svg"
    path_json = dir_keluaran / f"{nama_dasar}_manifest.json"

    fig.savefig(path_png, dpi=dpi, facecolor="#FFFFFF", edgecolor="#FFFFFF")
    fig.savefig(path_svg, facecolor="#FFFFFF", edgecolor="#FFFFFF")

    manifest = {
        "nama_figur": nama_dasar,
        "dibuat_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ukuran_inci": [round(float(v), 3) for v in fig.get_size_inches()],
        "ukuran_mm": [round(float(v * MM_PER_INCI), 1) for v in fig.get_size_inches()],
        "dpi_png": dpi,
        "berkas": {
            "png": str(path_png),
            "svg": str(path_svg),
        },
        "provenansi": provenansi,
    }
    path_json.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"png": path_png, "svg": path_svg, "manifest": path_json}
