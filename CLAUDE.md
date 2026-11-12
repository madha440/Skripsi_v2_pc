# Skripsi: Two-Stage vs Single-Stage MTL untuk Morfologi RBC (Edge AI)

Madha, Elins UGM. Pembimbing: Bu Ika Candradewi.
Sidang: 4 Desember 2026. Naskah target rampung 25-27 November.

## Lingkup final (dikonfirmasi pembimbing, 11 Nov 2026)
- Presisi Jetson: FP16 saja. QAT/INT8 dibuang.
- Dataset Hilal: dikeluarkan. Pakai Roboflow v8 (170 gambar, 5-fold CV).
- KD: hanya jika semua P0 dan P1 selesai.
- Teardrop/Schistocyte: cukup analisis kesalahan, tanpa anotasi ulang.
- Ablasi single-stage dipangkas, dijalankan hanya di YOLO11n.
- Versi minimum yang cukup untuk sidang: two-stage vs single-stage, Stage 1 n vs m,
Stage 2 V3 vs V4, benchmark FP16 di Jetson.
- Jetson Nano B01: slot tersedia 13 Nov - 13 Des 2026 (dari Hilal). JetPack 4.6 / TensorRT 8.2.
Risiko: DySample (grid_sample) mungkin tidak didukung TRT 8.2.



## Prioritas
P0 (wajib): hasil two-stage vs single-stage yang sudah ada; benchmark FP16 Jetson Nano B01
  untuk model yang sudah ada (uji ekspor ONNX/TensorRT sedini mungkin).
P1: CBAM (none/neck/head/backbone), DySample (0/1/2 blok), Stage 1 n vs m, Stage 2 V3 vs V4.
P2: resolusi 480/640/800 (960 dibuang), YOLO11m single-stage dari kombinasi terbaik, KD.
Dibuang: copy-paste, QAT/INT8, dataset Hilal.

## Status (verifikasi terhadap repo sebelum dipercaya)
- Selesai: Stage 1 YOLO11n (mask mAP50 0.987), Stage 2 V3 (konfigurasi terbaik macro-F1 0.650),
  single-stage MTL baseline, evaluasi gabungan (e2e macro-F1 two-stage ~0.613 vs single ~0.538).
- Kode CBAM ada di train_single_stage.py (key: cbam) tetapi BELUM pernah ditraining/diuji.
- DySample: belum ada.
- Belum: Stage 1 YOLO11m, MobileNetV4, semua ablasi single-stage, benchmark Jetson, Bab 4-5.
- Jetson Nano B01 masih dipakai Hilal; slot perlu dijadwalkan. JetPack 4.6 / TensorRT 8.2.
  Risiko: DySample (grid_sample) mungkin tidak didukung TRT 8.2.

## Aturan kerja
- Smoke test 1 fold + uji ekspor ONNX sebelum training 5-fold apa pun.
- Evaluasi semua varian dengan src/eval/compare_architectures.py (cls macro-F1 dan e2e macro-F1).
- Noise antar-seed ~0.01 macro-F1: selisih lebih kecil dari itu jangan diklaim nyata.
- Jangan commit atau push tanpa diminta. Jangan hapus file.
- Ubah satu komponen per ablasi, tahan yang lain, tulis konfigurasi lengkap tiap variasi.
- Tulisan: tanpa em-dash, hindari kata "terbaik/optimal", ikuti struktur bab pedoman.
- Naskah ada di Skripsi_Madha.docx (Bab 1-3 draft, Bab 4 menunggu hasil, Bab 5 belum).

## Jadwal
11-12 Nov: smoke test CBAM neck + uji ekspor ONNX; YOLO11m Stage 1 semalaman; hubungi Hilal soal slot Jetson.
13 Nov: ambil Jetson, uji ekspor ONNX + engine TRT FP16 untuk model yang sudah ada
  (Stage 1 n, Stage 2 V3, single-stage baseline). DySample + smoke test; MobileNetV4; antrekan varian CBAM.
13-14 Nov: DySample + smoke test; MobileNetV4; antrekan varian CBAM semalaman.
15-19 Nov: selesaikan DySample, jalankan compare_architectures.py; rapikan Bab 3, kerangka Bab 4.
20-23 Nov: benchmark Jetson FP16; isi Bab 4.
24-27 Nov: Bab 5, abstrak, revisi, PPT sidang.