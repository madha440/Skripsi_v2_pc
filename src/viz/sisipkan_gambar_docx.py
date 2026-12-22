"""Sisipkan 9 figur baru (Batch 1-4) ke Draf Skripsi -> Draf_Skripsi_Fadhil_Ramadhani_v3.docx.

Menggunakan penyuntingan XML langsung di dalam arsip ZIP .docx agar seluruh gaya,
persamaan OMML, header/footer, tabel, dan gambar lama dari versi v2 tetap utuh.
"""

from __future__ import annotations

import copy
import re
import zipfile
from pathlib import Path

from xml.etree import ElementTree as ET

from PIL import Image

SRC_DOCX = Path(r"c:\Users\user\Kuliah\sem 8\Skripsi\Draf_Skripsi_Fadhil_Ramadhani_v2.docx")
DST_DOCX = Path(r"c:\Users\user\Kuliah\sem 8\Skripsi\Draf_Skripsi_Fadhil_Ramadhani_v3.docx")
FIG_DIR = Path(r"c:\Users\user\skripsi_tal_v2\results\figures\skripsi_v2")

# Lebar area cetak A4 DIKE 2025: 140 mm = 5040000 EMU (1 mm = 36000 EMU)
LEBAR_TARGET_MM = 140.0
EMU_PER_MM = 36000

NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_WP = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_PIC = "http://schemas.openxmlformats.org/drawingml/2006/picture"
NS_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"

W = f"{{{NS_W}}}"
R = f"{{{NS_R}}}"
WP = f"{{{NS_WP}}}"
A = f"{{{NS_A}}}"
PIC = f"{{{NS_PIC}}}"

# Daftar 9 figur baru:
# (kata_kunci_jangkar, nama_file_png, label_nomor, judul_caption, kalimat_rujukan)
FIGUR_BARU = [
    (
        "Naruenatthanaset dkk. (2021) mengembangkan dataset Chula RBC-12",
        "fig2_galeri_12kelas_chula.png",
        "Gambar 2.1",
        "Contoh morfologi 12 kelas sel darah merah Chula RBC-12 (potongan jendela seragam 96 × 96 px)",
        "Ilustrasi representatif kedua belas kelas morfologi sel darah merah pada dataset Chula RBC-12 dengan skala piksel seragam ditampilkan pada Gambar 2.1.",
    ),
    (
        "Gambar 3.4 Arsitektur MobileNetV3-Small",
        "fig3_alur_crop_tetap_96_224.png",
        "Gambar 3.5",
        "Alur pemotongan jendela tetap 96 × 96 px dan perbesaran seragam ke 224 × 224 px pada Stage 2",
        "Tahapan pemotongan jendela tetap 96 × 96 px hingga klasifikasi pada MobileNetV3-Small yang menjaga skala relatif antar sel ditampilkan pada Gambar 3.5.",
    ),
    (
        "Gambar 3.6 Arsitektur single-stage MTL",
        "fig3_blok_residual_mtl.png",
        "Gambar 3.7",
        "Modifikasi cabang klasifikasi (cv3, mode extend) dan struktur internal blok residual Conv 3×3 berinisialisasi identitas",
        "Rincian penyisipan blok residual Conv 3×3 pada cabang klasifikasi (cv3) beserta skema inisialisasi identitasnya ditunjukkan pada Gambar 3.7.",
    ),
    (
        "Gambar 3.7 Modifikasi cabang klasifikasi",
        "fig3_efek_augmentasi_scale.png",
        "Gambar 3.8",
        "Dampak augmentasi skala bawaan Ultralytics (scale = 0,5) dibanding konfigurasi B1 (scale = 0,0) terhadap ciri ukuran sel",
        "Ilustrasi dampak perubahan skala bawaan Ultralytics (scale = 0,5) dibanding konfigurasi B1 (scale = 0,0) terhadap diameter piksel Microcyte dan Macrocyte ditunjukkan pada Gambar 3.8.",
    ),
    (
        "Model diekspor ke ONNX dengan skrip export_onnx_c12.py",
        "fig4_flowchart_deployment_jetson.png",
        "Gambar 4.1",
        "Alur konversi model, pembangunan engine TensorRT, dan pengujian pada NVIDIA Jetson AGX Xavier",
        "Keseluruhan alur konversi bobot dari PC pelatihan, ekspor ONNX opset 17, hingga kompilasi dan pengujian TensorRT pada Jetson AGX Xavier dirangkum pada Gambar 4.1.",
    ),
    (
        "Kolom Tak terdeteksi berisi sel ground truth",
        "fig5_perbandingan_kualitatif_e2e.png",
        "Gambar 5.3",
        "Perbandingan kualitatif prediksi end-to-end pada satu citra uji Fold 0 (96 sel ground truth)",
        "Perbandingan kualitatif keluaran prediksi kedua arsitektur dan konfigurasi B1 pada satu citra uji Fold 0 ditampilkan pada Gambar 5.3.",
    ),
    (
        "Gambar 5.3 Perbandingan kualitatif",
        "fig5_visualisasi_internal_model.png",
        "Gambar 5.4",
        "Visualisasi internal model: peta atensi Grad-CAM MobileNetV3-Small (Stage 2) dan peta aktivasi blok residual cabang klasifikasi (single-stage MTL)",
        "Peta atensi Grad-CAM pada Stage 2 dan peta aktivasi blok residual cabang klasifikasi single-stage MTL (B1) ditampilkan pada Gambar 5.4.",
    ),
    (
        "FP16 paling menguntungkan two-stage, dengan latensi turun 19%",
        "fig5_rincian_latensi_jetson.png",
        "Gambar 5.5",
        "Rincian rata-rata latensi end-to-end per tahap dan sensitivitas latensi terhadap kepadatan sel pada Jetson AGX Xavier",
        "Rincian kontribusi tiap tahap pemrosesan terhadap latensi total serta hubungan latensi terhadap jumlah sel terdeteksi ditampilkan pada Gambar 5.5.",
    ),
    (
        "Selama operasi kontinu 10 menit pada FP16, FPS per menit stabil",
        "fig5_uji_termal_10menit_jetson.png",
        "Gambar 5.6",
        "Profil daya total, suhu GPU, dan stabilitas throughput selama uji kontinu 10 menit (FP16, mode MAXN)",
        "Profil deret waktu daya total, suhu GPU, dan kestabilan throughput per menit selama uji termal kontinu 10 menit disajikan pada Gambar 5.6.",
    ),
]

DAFTAR_GAMBAR_URUT = [
    ("Gambar 2.1 Contoh morfologi 12 kelas sel darah merah Chula RBC-12 (potongan jendela seragam 96 × 96 px)", "-"),
    ("Gambar 3.1 Bagan alir penelitian", "12"),
    ("Gambar 3.2 Contoh citra dan anotasi poligon", "15"),
    ("Gambar 3.3 Arsitektur YOLO11n-seg", "18"),
    ("Gambar 3.4 Arsitektur MobileNetV3-Small", "19"),
    ("Gambar 3.5 Alur pemotongan jendela tetap 96 × 96 px dan perbesaran seragam ke 224 × 224 px pada Stage 2", "-"),
    ("Gambar 3.6 Arsitektur single-stage MTL", "20"),
    ("Gambar 3.7 Modifikasi cabang klasifikasi (cv3, mode extend) dan struktur internal blok residual Conv 3×3 berinisialisasi identitas", "-"),
    ("Gambar 3.8 Dampak augmentasi skala bawaan Ultralytics (scale = 0,5) dibanding konfigurasi B1 (scale = 0,0) terhadap ciri ukuran sel", "-"),
    ("Gambar 4.1 Alur konversi model, pembangunan engine TensorRT, dan pengujian pada NVIDIA Jetson AGX Xavier", "-"),
    ("Gambar 5.1 Confusion matrix end-to-end two-stage (seed 0, lima fold, persen per baris)", "34"),
    ("Gambar 5.2 Confusion matrix end-to-end single-stage (seed 0, lima fold, persen per baris)", "34"),
    ("Gambar 5.3 Perbandingan kualitatif prediksi end-to-end pada satu citra uji Fold 0 (96 sel ground truth)", "-"),
    ("Gambar 5.4 Visualisasi internal model: peta atensi Grad-CAM MobileNetV3-Small (Stage 2) dan peta aktivasi blok residual cabang klasifikasi (single-stage MTL)", "-"),
    ("Gambar 5.5 Rincian rata-rata latensi end-to-end per tahap dan sensitivitas latensi terhadap kepadatan sel pada Jetson AGX Xavier", "-"),
    ("Gambar 5.6 Profil daya total, suhu GPU, dan stabilitas throughput selama uji kontinu 10 menit (FP16, mode MAXN)", "-"),
]


def daftarkan_ns(raw_xml: bytes, default_ns: str | None = None) -> None:
    """Daftarkan seluruh pasangan prefix->URI dari XML asli agar serialisasi tidak mengubah prefix."""
    teks = raw_xml.decode("utf-8", errors="ignore")
    for pref, uri in re.findall(r'xmlns:([A-Za-z0-9_]+)="([^"]+)"', teks[:6000]):
        if pref in ("xml", "xmlns") or re.match(r"^ns\d+$", pref):
            continue
        ET.register_namespace(pref, uri)
    if default_ns:
        ET.register_namespace("", default_ns)
    # Pastikan prefix gambar/drawing juga terdaftar
    ET.register_namespace("a", NS_A)
    ET.register_namespace("pic", NS_PIC)
    ET.register_namespace("wp", NS_WP)
    ET.register_namespace("r", NS_R)


def teks_paragraf(p: ET.Element) -> str:
    return "".join(t.text or "" for t in p.iter(f"{W}t"))


def buat_paragraf_teks(teks: str, spasi: int = 360, align: str = "both", indent_cm: float = 1.27, bold: bool = False) -> ET.Element:
    p = ET.Element(f"{W}p")
    pPr = ET.SubElement(p, f"{W}pPr")
    spacing = ET.SubElement(pPr, f"{W}spacing")
    spacing.set(f"{W}before", "60")
    spacing.set(f"{W}after", "60")
    spacing.set(f"{W}line", str(spasi))
    spacing.set(f"{W}lineRule", "auto")
    jc = ET.SubElement(pPr, f"{W}jc")
    jc.set(f"{W}val", align)
    if indent_cm > 0:
        ind = ET.SubElement(pPr, f"{W}ind")
        ind.set(f"{W}firstLine", str(int(round(indent_cm / 2.54 * 1440))))

    r = ET.SubElement(p, f"{W}r")
    rPr = ET.SubElement(r, f"{W}rPr")
    rFonts = ET.SubElement(rPr, f"{W}rFonts")
    for attr in ("ascii", "hAnsi", "cs"):
        rFonts.set(f"{W}{attr}", "Times New Roman")
    sz = ET.SubElement(rPr, f"{W}sz")
    sz.set(f"{W}val", "24")  # 12 pt
    szCs = ET.SubElement(rPr, f"{W}szCs")
    szCs.set(f"{W}val", "24")
    if bold:
        ET.SubElement(rPr, f"{W}b")
    t = ET.SubElement(r, f"{W}t")
    t.text = teks
    return p


def buat_paragraf_caption(label: str, judul: str) -> ET.Element:
    p = ET.Element(f"{W}p")
    pPr = ET.SubElement(p, f"{W}pPr")
    spacing = ET.SubElement(pPr, f"{W}spacing")
    spacing.set(f"{W}before", "40")
    spacing.set(f"{W}after", "160")
    spacing.set(f"{W}line", "240")  # 1 spasi
    spacing.set(f"{W}lineRule", "auto")
    jc = ET.SubElement(pPr, f"{W}jc")
    jc.set(f"{W}val", "center")

    def add_run(teks: str, bold: bool = False):
        r = ET.SubElement(p, f"{W}r")
        rPr = ET.SubElement(r, f"{W}rPr")
        rFonts = ET.SubElement(rPr, f"{W}rFonts")
        for attr in ("ascii", "hAnsi", "cs"):
            rFonts.set(f"{W}{attr}", "Times New Roman")
        sz = ET.SubElement(rPr, f"{W}sz")
        sz.set(f"{W}val", "22")  # 11 pt rapi untuk caption panjang
        szCs = ET.SubElement(rPr, f"{W}szCs")
        szCs.set(f"{W}val", "22")
        if bold:
            ET.SubElement(rPr, f"{W}b")
        t = ET.SubElement(r, f"{W}t")
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = teks

    add_run(label + " ", bold=True)
    add_run(judul, bold=False)
    return p


def buat_paragraf_gambar(rid: str, docpr_id: int, nama_media: str, cx_emu: int, cy_emu: int) -> ET.Element:
    p = ET.Element(f"{W}p")
    pPr = ET.SubElement(p, f"{W}pPr")
    spacing = ET.SubElement(pPr, f"{W}spacing")
    spacing.set(f"{W}before", "120")
    spacing.set(f"{W}after", "40")
    spacing.set(f"{W}line", "240")
    spacing.set(f"{W}lineRule", "auto")
    jc = ET.SubElement(pPr, f"{W}jc")
    jc.set(f"{W}val", "center")
    ET.SubElement(pPr, f"{W}keepNext")

    r = ET.SubElement(p, f"{W}r")
    drawing = ET.SubElement(r, f"{W}drawing")
    inline = ET.SubElement(
        drawing, f"{WP}inline",
        distT="0", distB="0", distL="0", distR="0",
    )
    ET.SubElement(inline, f"{WP}extent", cx=str(cx_emu), cy=str(cy_emu))
    ET.SubElement(inline, f"{WP}effectExtent", l="0", t="0", r="0", b="0")
    ET.SubElement(inline, f"{WP}docPr", id=str(docpr_id), name=nama_media)
    cNv = ET.SubElement(inline, f"{WP}cNvGraphicFramePr")
    ET.SubElement(cNv, f"{A}graphicFrameLocks", noChangeAspect="1")

    graphic = ET.SubElement(inline, f"{A}graphic")
    gd = ET.SubElement(graphic, f"{A}graphicData", uri=NS_PIC)
    pic = ET.SubElement(gd, f"{PIC}pic")

    nvPicPr = ET.SubElement(pic, f"{PIC}nvPicPr")
    ET.SubElement(nvPicPr, f"{PIC}cNvPr", id=str(docpr_id), name=nama_media)
    ET.SubElement(nvPicPr, f"{PIC}cNvPicPr")

    blipFill = ET.SubElement(pic, f"{PIC}blipFill")
    blip = ET.SubElement(blipFill, f"{A}blip")
    blip.set(f"{R}embed", rid)
    stretch = ET.SubElement(blipFill, f"{A}stretch")
    ET.SubElement(stretch, f"{A}fillRect")

    spPr = ET.SubElement(pic, f"{PIC}spPr")
    xfrm = ET.SubElement(spPr, f"{A}xfrm")
    ET.SubElement(xfrm, f"{A}off", x="0", y="0")
    ET.SubElement(xfrm, f"{A}ext", cx=str(cx_emu), cy=str(cy_emu))
    prst = ET.SubElement(spPr, f"{A}prstGeom", prst="rect")
    ET.SubElement(prst, f"{A}avLst")

    return p


def ganti_teks_dalam_paragraf(p: ET.Element, lama: str, baru: str) -> bool:
    gabung = teks_paragraf(p)
    if lama not in gabung:
        return False
    diubah = False
    for t in p.iter(f"{W}t"):
        if t.text and lama in t.text:
            t.text = t.text.replace(lama, baru)
            diubah = True
    return diubah


def buat_entry_daftar_gambar(template_p: ET.Element, judul: str, halaman: str) -> ET.Element:
    p = copy.deepcopy(template_p)
    for child in list(p):
        if child.tag != f"{W}pPr":
            p.remove(child)

    def add_run(teks: str):
        r = ET.SubElement(p, f"{W}r")
        rPr = ET.SubElement(r, f"{W}rPr")
        rFonts = ET.SubElement(rPr, f"{W}rFonts")
        for attr in ("ascii", "hAnsi", "cs"):
            rFonts.set(f"{W}{attr}", "Times New Roman")
        sz = ET.SubElement(rPr, f"{W}sz")
        sz.set(f"{W}val", "22")
        szCs = ET.SubElement(rPr, f"{W}szCs")
        szCs.set(f"{W}val", "22")
        t = ET.SubElement(r, f"{W}t")
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = teks

    add_run(judul)
    r_tab = ET.SubElement(p, f"{W}r")
    ET.SubElement(r_tab, f"{W}tab")
    add_run(halaman)
    return p


def main() -> None:
    with zipfile.ZipFile(SRC_DOCX, "r") as zin:
        items = {name: zin.read(name) for name in zin.namelist()}

    daftarkan_ns(items["word/document.xml"])
    doc_root = ET.fromstring(items["word/document.xml"])
    rels_root = ET.fromstring(items["word/_rels/document.xml.rels"])
    ct_root = ET.fromstring(items["[Content_Types].xml"])

    # Pastikan ekstensi png terdaftar di [Content_Types].xml
    ada_png = any(el.get("Extension", "").lower() == "png" for el in ct_root.findall(f"{{{NS_CT}}}Default"))
    if not ada_png:
        el = ET.SubElement(ct_root, f"{{{NS_CT}}}Default")
        el.set("Extension", "png")
        el.set("ContentType", "image/png")

    # Tentukan nomor rId dan docPr id tertinggi yang sudah ada
    rid_nums = [int(m.group(1)) for el in rels_root for m in [re.match(r"rId(\d+)", el.get("Id", ""))] if m]
    next_rid = max(rid_nums, default=0) + 1
    docpr_nums = [int(el.get("id")) for el in doc_root.iter(f"{WP}docPr") if el.get("id", "").isdigit()]
    next_docpr = max(docpr_nums, default=100) + 1

    # 1. Renumber Gambar 3.5 -> Gambar 3.6 di batang tubuh (sebelum penyisipan baru)
    body = doc_root.find(f"{W}body")
    n_renum = 0
    for p in body.findall(f"{W}p"):
        if ganti_teks_dalam_paragraf(p, "Gambar 3.5", "Gambar 3.6"):
            n_renum += 1
    print(f"Renumber Gambar 3.5 -> Gambar 3.6: {n_renum} paragraf")

    # 2. Sisipkan 9 figur baru + kalimat rujukan + caption
    terpasang = 0
    for jangkar, fname, label, judul, rujukan in FIGUR_BARU:
        src_png = FIG_DIR / fname
        assert src_png.exists(), f"Berkas tidak ditemukan: {src_png}"
        media_name = f"skripsi_v2_{fname}"
        items[f"word/media/{media_name}"] = src_png.read_bytes()

        with Image.open(src_png) as im:
            w_px, h_px = im.size
        cx_emu = int(round(LEBAR_TARGET_MM * EMU_PER_MM))
        cy_emu = int(round(cx_emu * (h_px / w_px)))

        rid = f"rId{next_rid}"
        next_rid += 1
        rel = ET.SubElement(rels_root, f"{{{NS_REL}}}Relationship")
        rel.set("Id", rid)
        rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
        rel.set("Target", f"media/{media_name}")

        # Cari paragraf jangkar di body (hindari baris DAFTAR GAMBAR dengan melewati bagian awal)
        target_p = None
        for p in body.findall(f"{W}p"):
            teks_p = teks_paragraf(p)
            if jangkar in teks_p and not teks_p.strip().endswith(("18", "19", "20", "34", "12", "15")):
                target_p = p
                break
        if target_p is None:
            for p in body.findall(f"{W}p"):
                if jangkar in teks_paragraf(p):
                    target_p = p
                    break
        if target_p is None:
            print(f"[PERINGATAN] Jangkar tidak ditemukan untuk {label}: {jangkar}")
            continue

        idx = list(body).index(target_p)
        p_rujuk = buat_paragraf_teks(rujukan)
        p_img = buat_paragraf_gambar(rid, next_docpr, media_name, cx_emu, cy_emu)
        next_docpr += 1
        p_cap = buat_paragraf_caption(label, judul)

        body.insert(idx + 1, p_rujuk)
        body.insert(idx + 2, p_img)
        body.insert(idx + 3, p_cap)
        terpasang += 1
        print(f"OK sisip {label}: {fname} ({w_px}x{h_px} px)")

    # 3. Perbarui bagian DAFTAR GAMBAR (ganti 7 entri lama dengan 16 entri urut)
    paras_now = body.findall(f"{W}p")
    idx_dg_hdr = None
    for i, p in enumerate(paras_now):
        if teks_paragraf(p).strip() == "DAFTAR GAMBAR":
            idx_dg_hdr = i
            break
    if idx_dg_hdr is not None:
        entri_lama = []
        j = idx_dg_hdr + 1
        while j < len(paras_now) and teks_paragraf(paras_now[j]).strip().startswith("Gambar "):
            entri_lama.append(paras_now[j])
            j += 1
        if entri_lama:
            template_p = copy.deepcopy(entri_lama[0])
            pos_awal = list(body).index(entri_lama[0])
            for old_p in entri_lama:
                body.remove(old_p)
            for k, (jdl, hal) in enumerate(DAFTAR_GAMBAR_URUT):
                body.insert(pos_awal + k, buat_entry_daftar_gambar(template_p, jdl, hal))
            print(f"DAFTAR GAMBAR diperbarui: {len(entri_lama)} -> {len(DAFTAR_GAMBAR_URUT)} entri")

    items["word/document.xml"] = ET.tostring(doc_root, xml_declaration=True, encoding="UTF-8")
    ET.register_namespace("", NS_REL)
    items["word/_rels/document.xml.rels"] = ET.tostring(rels_root, xml_declaration=True, encoding="UTF-8")
    ET.register_namespace("", NS_CT)
    items["[Content_Types].xml"] = ET.tostring(ct_root, xml_declaration=True, encoding="UTF-8")

    with zipfile.ZipFile(DST_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in items.items():
            if name.endswith("/"):
                continue
            zout.writestr(name, data)

    print(f"\nSelesai: {terpasang}/9 gambar disisipkan -> {DST_DOCX}")


if __name__ == "__main__":
    main()
