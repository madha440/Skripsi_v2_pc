"""Ubah DAFTAR TABEL dan DAFTAR GAMBAR di Draf_Skripsi_Fadhil_Ramadhani_v3.docx menjadi field otomatis Word.

Mekanisme OOXML standar Microsoft Word:
1. Setiap caption Tabel (2.1, 3.1-3.6, 4.1, 5.1-5.7) diberi field:
   `Tabel <bab>.` + `{ SEQ Tabel \* ARABIC \r 1 }` (awal bab) atau `{ SEQ Tabel \* ARABIC }`
   dengan styleId `Caption`.
2. Setiap caption Gambar (2.1, 3.1-3.8, 4.1, 5.1-5.6) diberi field:
   `Gambar <bab>.` + `{ SEQ Gambar \* ARABIC \r 1 }` (awal bab) atau `{ SEQ Gambar \* ARABIC }`
   dengan styleId `Caption`.
3. Blok statis DAFTAR TABEL diganti field otomatis `{ TOC \h \z \c "Tabel" }`.
4. Blok statis DAFTAR GAMBAR diganti field otomatis `{ TOC \h \z \c "Gambar" }`.
5. `word/settings.xml` diberi `<w:updateFields w:val="true"/>` agar Microsoft Word
   otomatis memperbarui seluruh daftar dan nomor halaman saat dokumen dibuka.
"""

from __future__ import annotations

import copy
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

DOCX_PATH = Path(r"c:\Users\user\Kuliah\sem 8\Skripsi\Draf_Skripsi_Fadhil_Ramadhani_v3.docx")

NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{NS_W}}}"


def daftarkan_ns(raw_xml: bytes) -> None:
    teks = raw_xml.decode("utf-8", errors="ignore")
    for pref, uri in re.findall(r'xmlns:([A-Za-z0-9_]+)="([^"]+)"', teks[:6000]):
        if pref in ("xml", "xmlns") or re.match(r"^ns\d+$", pref):
            continue
        ET.register_namespace(pref, uri)


def teks_paragraf(p: ET.Element) -> str:
    return "".join(t.text or "" for t in p.iter(f"{W}t"))


def buat_run_teks(teks: str, bold: bool = False, sz_val: str = "22") -> ET.Element:
    r = ET.Element(f"{W}r")
    rPr = ET.SubElement(r, f"{W}rPr")
    rFonts = ET.SubElement(rPr, f"{W}rFonts")
    for attr in ("ascii", "hAnsi", "cs"):
        rFonts.set(f"{W}{attr}", "Times New Roman")
    if bold:
        ET.SubElement(rPr, f"{W}b")
    sz = ET.SubElement(rPr, f"{W}sz")
    sz.set(f"{W}val", sz_val)
    szCs = ET.SubElement(rPr, f"{W}szCs")
    szCs.set(f"{W}val", sz_val)
    t = ET.SubElement(r, f"{W}t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = teks
    return r


def buat_runs_field_seq(nama_seq: str, angka_tampil: str, reset_ke_1: bool, bold: bool = True, sz_val: str = "22") -> list[ET.Element]:
    """Bangun rangkaian run Word untuk field SEQ (begin -> instrText -> separate -> cached -> end)."""
    instr = f" SEQ {nama_seq} \\* ARABIC \\r 1 " if reset_ke_1 else f" SEQ {nama_seq} \\* ARABIC "

    def rpr_base(parent: ET.Element) -> None:
        rPr = ET.SubElement(parent, f"{W}rPr")
        rFonts = ET.SubElement(rPr, f"{W}rFonts")
        for attr in ("ascii", "hAnsi", "cs"):
            rFonts.set(f"{W}{attr}", "Times New Roman")
        if bold:
            ET.SubElement(rPr, f"{W}b")
        sz = ET.SubElement(rPr, f"{W}sz")
        sz.set(f"{W}val", sz_val)
        szCs = ET.SubElement(rPr, f"{W}szCs")
        szCs.set(f"{W}val", sz_val)

    r_beg = ET.Element(f"{W}r")
    rpr_base(r_beg)
    ET.SubElement(r_beg, f"{W}fldChar", {f"{W}fldCharType": "begin"})

    r_ins = ET.Element(f"{W}r")
    rpr_base(r_ins)
    it = ET.SubElement(r_ins, f"{W}instrText", {"{http://www.w3.org/XML/1998/namespace}space": "preserve"})
    it.text = instr

    r_sep = ET.Element(f"{W}r")
    rpr_base(r_sep)
    ET.SubElement(r_sep, f"{W}fldChar", {f"{W}fldCharType": "separate"})

    r_val = buat_run_teks(angka_tampil, bold=bold, sz_val=sz_val)

    r_end = ET.Element(f"{W}r")
    rpr_base(r_end)
    ET.SubElement(r_end, f"{W}fldChar", {f"{W}fldCharType": "end"})

    return [r_beg, r_ins, r_sep, r_val, r_end]


def ubah_caption_ke_seq(p: ET.Element, jenis: str, bab_sebelumnya: dict[str, str], sz_val: str = "22") -> bool:
    """Ubah paragraf caption statis (`Tabel X.Y ...` / `Gambar X.Y ...`) menjadi field SEQ otomatis."""
    teks_penuh = teks_paragraf(p).strip()
    m = re.match(rf"^({jenis})\s+(\d+)\.(\d+)\s+(.+)$", teks_penuh)
    if not m:
        return False
    _, bab, nomor, judul = m.groups()
    reset = bab_sebelumnya.get(jenis) != bab
    bab_sebelumnya[jenis] = bab

    pPr = p.find(f"{W}pPr")
    if pPr is None:
        pPr = ET.Element(f"{W}pPr")
        p.insert(0, pPr)

    # Pasang styleId Caption (tanpa merusak alignment/spacing eksplisit di pPr)
    pStyle = pPr.find(f"{W}pStyle")
    if pStyle is None:
        pStyle = ET.Element(f"{W}pStyle")
        pPr.insert(0, pStyle)
    pStyle.set(f"{W}val", "Caption")

    # Pertahankan seluruh format paragraf (spacing, jc, keepNext); ganti run teks
    for child in list(p):
        if child.tag != f"{W}pPr":
            p.remove(child)

    p.append(buat_run_teks(f"{jenis} {bab}.", bold=True, sz_val=sz_val))
    for r in buat_runs_field_seq(jenis, nomor, reset_ke_1=reset, bold=True, sz_val=sz_val):
        p.append(r)
    p.append(buat_run_teks(f" {judul}", bold=False, sz_val=sz_val))
    return True


def buat_blok_toc_otomatis(
    nama_seq: str,
    template_p: ET.Element,
    entri_cache: list[tuple[str, str]],
) -> list[ET.Element]:
    """Bangun field otomatis `{ TOC \\h \\z \\c "<nama_seq>" }` lengkap dengan cache entri."""
    hasil: list[ET.Element] = []

    for i, (judul_entri, hal_cache) in enumerate(entri_cache):
        p = copy.deepcopy(template_p)
        for child in list(p):
            if child.tag != f"{W}pPr":
                p.remove(child)

        # Paragraf pertama membuka field TOC
        if i == 0:
            r_beg = ET.SubElement(p, f"{W}r")
            ET.SubElement(r_beg, f"{W}fldChar", {f"{W}fldCharType": "begin"})
            r_ins = ET.SubElement(p, f"{W}r")
            it = ET.SubElement(r_ins, f"{W}instrText", {"{http://www.w3.org/XML/1998/namespace}space": "preserve"})
            it.text = f' TOC \\h \\z \\c "{nama_seq}" '
            r_sep = ET.SubElement(p, f"{W}r")
            ET.SubElement(r_sep, f"{W}fldChar", {f"{W}fldCharType": "separate"})

        # Entri cached sementara (akan ditimpa Word otomatis saat Update Field)
        p.append(buat_run_teks(judul_entri, bold=False, sz_val="22"))
        r_tab = ET.SubElement(p, f"{W}r")
        ET.SubElement(r_tab, f"{W}tab")
        p.append(buat_run_teks(hal_cache, bold=False, sz_val="22"))

        # Paragraf terakhir menutup field TOC
        if i == len(entri_cache) - 1:
            r_end = ET.SubElement(p, f"{W}r")
            ET.SubElement(r_end, f"{W}fldChar", {f"{W}fldCharType": "end"})

        hasil.append(p)
    return hasil


def main() -> None:
    with zipfile.ZipFile(DOCX_PATH, "r") as zin:
        items = {name: zin.read(name) for name in zin.namelist()}

    daftarkan_ns(items["word/document.xml"])
    doc_root = ET.fromstring(items["word/document.xml"])
    body = doc_root.find(f"{W}body")

    # 1. Konversi seluruh caption Tabel & Gambar di batang tubuh (indeks > 165) ke field SEQ otomatis
    bab_terakhir: dict[str, str] = {}
    n_tbl, n_gbr = 0, 0
    for i, p in enumerate(body.findall(f"{W}p")):
        if i <= 165:
            continue
        t = teks_paragraf(p).strip()
        if re.match(r"^Tabel\s+\d+\.\d+\s+", t):
            if ubah_caption_ke_seq(p, "Tabel", bab_terakhir, sz_val="22"):
                n_tbl += 1
        elif re.match(r"^Gambar\s+\d+\.\d+\s+", t):
            if ubah_caption_ke_seq(p, "Gambar", bab_terakhir, sz_val="22"):
                n_gbr += 1
    print(f"Caption dikonversi ke field SEQ: Tabel={n_tbl}, Gambar={n_gbr}")

    # 2. Konversi blok DAFTAR TABEL dan DAFTAR GAMBAR menjadi field TOC otomatis
    for header_daftar, jenis in [("DAFTAR TABEL", "Tabel"), ("DAFTAR GAMBAR", "Gambar")]:
        paras_now = body.findall(f"{W}p")
        idx_hdr = next((i for i, p in enumerate(paras_now) if teks_paragraf(p).strip() == header_daftar), None)
        if idx_hdr is None:
            print(f"[PERINGATAN] Header {header_daftar} tidak ditemukan")
            continue

        entri_lama = []
        j = idx_hdr + 1
        while j < len(paras_now) and teks_paragraf(paras_now[j]).strip().startswith(f"{jenis} "):
            entri_lama.append(paras_now[j])
            j += 1
        if not entri_lama:
            print(f"[PERINGATAN] Tidak ada entri di bawah {header_daftar}")
            continue

        entri_cache = []
        for ep in entri_lama:
            teks = teks_paragraf(ep).strip()
            # Pisahkan judul dan nomor halaman akhir bila ada
            m = re.match(r"^(.*?)(\d+|-)$", teks)
            if m:
                entri_cache.append((m.group(1).strip(), m.group(2)))
            else:
                entri_cache.append((teks, "-"))

        template_p = copy.deepcopy(entri_lama[0])
        pos_awal = list(body).index(entri_lama[0])
        for old_p in entri_lama:
            body.remove(old_p)

        blok_baru = buat_blok_toc_otomatis(jenis, template_p, entri_cache)
        for k, np_el in enumerate(blok_baru):
            body.insert(pos_awal + k, np_el)
        print(f"{header_daftar} -> field otomatis TOC \\h \\z \\c \"{jenis}\" ({len(blok_baru)} entri)")

    # 3. Aktifkan updateFields di word/settings.xml agar Word otomatis memperbarui nomor & daftar saat dibuka
    if "word/settings.xml" in items:
        daftarkan_ns(items["word/settings.xml"])
        set_root = ET.fromstring(items["word/settings.xml"])
        uf = set_root.find(f"{W}updateFields")
        if uf is None:
            uf = ET.SubElement(set_root, f"{W}updateFields")
        uf.set(f"{W}val", "true")
        items["word/settings.xml"] = ET.tostring(set_root, xml_declaration=True, encoding="UTF-8")
        print("word/settings.xml: updateFields=true diaktifkan")

    daftarkan_ns(items["word/document.xml"])
    items["word/document.xml"] = ET.tostring(doc_root, xml_declaration=True, encoding="UTF-8")

    # Simpan kembali ke DOCX tanpa entri folder kosong
    with zipfile.ZipFile(DOCX_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in items.items():
            if name.endswith("/"):
                continue
            zout.writestr(name, data)

    print(f"\nSelesai memperbarui: {DOCX_PATH}")


if __name__ == "__main__":
    main()
