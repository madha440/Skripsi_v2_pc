---
description: Aturan format Pedoman TA Sarjana DIKE 2025 dan konvensi gaya penulisan naskah skripsi, Technical Report, slide seminar, dan artikel jurnal. Baca sebelum menyusun atau menyunting dokumen naskah.
trigger: model_decision
---

# Aturan Penulisan Naskah Skripsi (Pedoman DIKE 2025)

## Format Dokumen (.docx)
- **Kertas & margin**: A4; margin atas dan kiri 4 cm, bawah dan kanan 3 cm.
- **Tipografi**: Times New Roman 12 pt; spasi 1,5 (1 spasi untuk daftar isi, daftar tabel/gambar, judul tabel/gambar, dan daftar pustaka); alinea menjorok 1,27 cm.
- **Penomoran bab**: `BAB I PENDAHULUAN` (huruf kapital tebal 14 pt, tengah, angka Romawi besar); subbab `1.1`, anak subbab `1.1.1`; tingkat berikutnya tanpa nomor, cetak tebal.
- **Tabel & gambar**: judul tabel di atas (tebal, tanpa titik akhir, nomor ikut bab mis. `Tabel 3.1`); judul gambar di bawah. Setiap tabel/gambar wajib dirujuk di teks sebelum muncul. Data yang sudah ditabelkan tidak diulang dalam bentuk grafik.
- **Persamaan matematika**: gunakan objek **Equation Word (OMML)**, bukan teks biasa, dengan nomor persamaan rata kanan `(3.1)`.

## Gaya Bahasa & Konsistensi Istilah
- **Kalimat ilmiah**: gunakan kalimat pasif tanpa kata ganti orang pertama (*aku, penulis, peneliti*). Hindari mengawali kalimat dengan *"Maka"*, *"Sehingga"*, atau *"Sedangkan"*. Bilangan di awal kalimat dieja.
- **Tanda baca & diksi wajib**:
  - Tulis tanpa tanda pisah panjang (*em-dash*); gunakan koma, titik dua, atau tanda kurung.
  - Ganti kata superlatif *"terbaik"* dan *"optimal"* pada kalimat sendiri dengan ungkapan terukur (mis. *"tertinggi"*, *"paling akurat"*, *"lebih efisien"*).
- **Angka & satuan**: pemisah desimal memakai **koma** (`0,651`), pemisah ribuan memakai titik (`14.090`), satuan memakai singkatan resmi tanpa titik (`ms`, `W`, `mJ`, `GB`).
- **Istilah asing**: cetak miring (*italic*) untuk istilah Inggris yang tidak diserap baku (mis. *end-to-end*, *two-stage*, *single-stage*, *deep learning*, *instance segmentation*, *bounding box*, *hard constraint*, *early stopping*).
- **Nama model konsisten**: selalu tulis `YOLO11n-seg` (bukan `YOLOv11n-Seg`) dan `MobileNetV3-Small`.
- **Sitasi & daftar pustaka**: gaya Harvard dengan `dkk.` secara konsisten; daftar pustaka memuat semua penulis lengkap, urut abjad, baris kedua menjorok (*hanging indent*).

## Struktur Cerita Naskah
- Jaga alur tetap **lurus** (satu jalur argumen dari RM1 ke RM2 ke RM3) tanpa menambah cabang analisis *"bagaimana jika"* di batang tubuh naskah.
- Eksplorasi awal 13 kelas (Ablation A) ditempatkan di Lampiran A, dirujuk ringkas satu paragraf di Bab V.
- Tabel *hard constraint* memakai ambang proposal apa adanya tanpa kolom tambahan; kriteria yang gagal dilaporkan apa adanya secara objektif.
