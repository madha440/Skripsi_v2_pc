# Skripsi: Two-Stage vs Single-Stage MTL untuk Morfologi RBC (Edge AI)

Madha, Elins UGM. Pembimbing: Bu Ika Candradewi.
Sidang: 4 Desember 2026. Naskah target rampung 25-27 November.
Terakhir diperbarui: 14 Nov 2026 (setelah bimbingan 13 Nov).

## Lingkup final (dikonfirmasi pembimbing, 11 dan 13 Nov 2026)
- Presisi Jetson: FP16 saja. QAT/INT8 dibuang.
- Dataset Hilal: dikeluarkan. Pakai Roboflow v8 (170 gambar, 5-fold CV).
- 13 Nov: kelas Uncategorized DIHAPUS TOTAL (label Stage 1, Stage 2, single-stage, dan evaluasi). Semua hasil
  baru memakai 12 kelas. Hasil lama 13 kelas tetap disimpan dan harus disebut "13 kelas" di naskah.
- 13 Nov: Ablation B (data-centric, B1 sampai B6) disetujui. Lihat bagian Ablation B di bawah.
- KD: hanya jika semua P0 dan P1 selesai. TTA dan ambang per kelas (tanpa training ulang): hanya jika ada waktu
  setelah Ablation B.
- Teardrop/Schistocyte: cukup analisis kesalahan, tanpa anotasi ulang.
- Ablasi single-stage dipangkas, dijalankan hanya di YOLO11n.
- Perangkat edge: Jetson Xavier milik Bu Ika, diakses lewat Tailscale. Seri (NX atau AGX), JetPack, dan TensorRT
  belum diketahui. Akses menunggu kabar dari Bu Ika bahwa Jetson sudah tidak dipakai. Ini menggantikan rencana
  Jetson Nano B01 (JetPack 4.6, TensorRT 8.2). Engine TensorRT harus dibangun di perangkat target, dan versi
  TensorRT di Xavier mungkin berbeda dari 8.2 (cek ulang risiko DySample/grid_sample setelah login).
- Versi minimum yang cukup untuk sidang: two-stage vs single-stage, Stage 1 n vs m, Stage 2 V3 vs V4,
  benchmark FP16 di Jetson.

## Model
- Two-stage: Stage 1 = YOLO11n-seg satu kelas ("sel"), imgsz 640. Stage 2 = MobileNetV3-Small (torchvision,
  bobot ImageNet) pada crop jendela tetap 96 piksel diubah ke 224, jitter pusat crop +-15% dari box GT,
  label smoothing 0.1, weight decay 0.05, bobot kelas 1/sqrt(frekuensi). Varian pembanding: MobileNetV4-Conv-Small.
- Single-stage: YOLO11n-seg MTL (cabang klasifikasi native dengan blok residual Conv 3x3 berinisialisasi identitas,
  BCE berbobot pos_weight=(n_maks/n)^0.5 dibatasi 10).

## Data dan 12 kelas
- data/chula_v8 sudah 12 kelas (dibuat oleh src/data/remove_uncategorized.py: 66 baris dihapus, 28 file label).
- Cadangan: data/chula_v8_13kelas (salinan penuh) dan data/chula_v8/_uncategorized_backup (label dan yaml asli).
  data/ ada di .gitignore, jadi perubahan label TIDAK ikut ter-commit.
- Run baru memakai akhiran _c12 dan config *_c12*.yaml. Jangan menimpa run atau CSV 13 kelas.
- Cache evaluasi runs/compare/*/fold_k.pkl dibuat dari model 13 kelas dan menyimpan GT sendiri. Jangan jalankan
  ulang compare_architectures.py pada model 13 kelas terhadap label baru. Untuk analisis tambahan dari cache
  pakai src/eval/c3_confusion_from_cache.py.
- Skrip yang masih menulis keras 13 kelas (ubah sebelum dipakai untuk 12 kelas): src/eval/export_single_stage_preds.py,
  src/eval/plot_confusion_matrix.py, src/eval/paired_bootstrap.py (versi lama, 13 kelas), src/export/export_onnx_stage2_mnv4.py.
  Skrip training dan compare_architectures.py sudah membaca kelas dari data.yaml (label "(N kelas)" mengikuti jumlah kelas).
- Evaluasi 12 kelas: configs/compare_c12_{s0,B1_s0,B3_s0,B4_s0}.yaml, lalu src/eval/paired_bootstrap_c12.py
  (hasil: results/compare/paired_bootstrap_c12_summary.csv). Otomatis lewat scripts/run_c12_eval.sh (menunggu antrean training).

## Prioritas
P0 (wajib): hasil two-stage vs single-stage 12 kelas (baseline c12); benchmark FP16 Jetson Xavier untuk model
  final (uji ekspor ONNX/TensorRT sedini mungkin, engine dibangun di Xavier).
P1: Ablation B (lihat bawah), Stage 1 n vs m, Stage 2 V3 vs V4.
P2: KD, TTA, ambang per kelas.
Dibuang: copy-paste, QAT/INT8, dataset Hilal, DySample (tidak ada training atau hasil di repo, hanya uji ekspor).

## Ablation B (data-centric, satu perubahan per ablasi terhadap baseline c12; dua seed, B5 hanya Stage 2)
Audit augmentasi aktual (args.yaml, 14 Nov): single-stage dan Stage 1 memakai default Ultralytics: scale 0.5,
hsv_h 0.015, hsv_s 0.7, hsv_v 0.4, mosaic 1.0, translate 0.1, fliplr 0.5, erasing 0.4, auto_augment randaugment.
Stage 2: flip, rot90, ColorJitter (brightness 0.2, saturation 0.15, hue 0.03), jitter hanya menggeser pusat
crop (skala sel tetap karena jendela crop tetap).
- B1 single-stage, scale 0.0 (configs/single_stage_mtl_c12_B1_noscale.yaml). SELESAI, dua seed, mendukung hipotesis ukuran
- B2 single-stage, hsv_h/s/v = 0 (configs/single_stage_mtl_c12_B2_nohsv*.yaml). SELESAI dua seed: +0.010 / +0.007, CI memuat nol, tidak terbukti
- B3 Stage 2, color_aug false (configs/stage2_c12_B3_nocolor.yaml). SELESAI dua seed: -0.016 / -0.007 (rata-rata -0.012), tidak mendukung hipotesis warna, besarnya dekat noise
- B4 Stage 2, jitter 0.0 (configs/stage2_c12_B4_nojitter.yaml). Mekanismenya lemah, prioritas terendah. SELESAI dua seed: +0.002 / -0.004, tidak ada efek
- B5 fitur luas sel (src/stage2/train_stage2_area.py, configs/stage2_c12_B5_area*.yaml). SELESAI di Stage 2 dengan box GT,
  dua seed (scripts/run_c12_B5.sh, run_c12_B5_s1.sh): tidak ada efek konsisten (macro-F1 Stage 2 +0.010 dan +0.004,
  efek per kelas tidak berulang). Evaluasi e2e (box prediksi Stage 1) tidak dikerjakan
- B6 kombinasi dari yang berhasil: hanya B1 yang nyata, B6 opsional (B1 + B2 di single-stage), belum dikerjakan
Antrean seed 0: scripts/run_c12_queue.sh (logs/c12/status.log). Seed 1: scripts/run_c12_s1_all.sh (logs/c12_s1/status.log), sisa Ablation B: scripts/run_c12_ablB_rest.sh (logs/c12_ablB/status.log),
termasuk evaluasi. Bootstrap: src/eval/paired_bootstrap_c12_seeds.py (paired_bootstrap_c12_seeds_summary.csv) dan
paired_bootstrap_c12_ablB.py (paired_bootstrap_c12_ablB_summary.csv), keduanya di results/compare/.

## Status (verifikasi terhadap repo sebelum dipercaya)
- Ada hasil di results/ (13 kelas): Stage 1 YOLO11n, Stage 2 V3 (konfigurasi terbaik macro-F1 sekitar 0.650)
  dan V4 (3 seed), single-stage MTL baseline, CBAM neck, cls-gain a dan b, YOLO11m single-stage,
  evaluasi gabungan (e2e macro-F1 two-stage sekitar 0.613 vs single sekitar 0.538), paired bootstrap, C1 C2 C3.
- Stage 1 YOLO11m: ada runs/stage1/yolo11m_640_s0 dan info, tetapi CSV agregat tidak ada di results/stage1.
  Verifikasi sebelum diklaim selesai.
- 12 kelas (c12), e2e macro-F1, seed 0 / seed 1: two-stage 0.6500 / 0.6528; single-stage default 0.5837 / 0.5903;
  single-stage B1 0.6246 / 0.6154. Selisih two-stage - single default +0.066 / +0.063 (rata-rata +0.064);
  B1 - default +0.041 / +0.025; two-stage - single B1 +0.026 / +0.037 (rata-rata +0.031, CI [+0.020, +0.043]).
  Augmentasi skala menjelaskan sekitar 51% gap, keunggulan two-stage tetap ada. B2 +0.009, B3 -0.012, B4 -0.001 (rata-rata dua seed; hanya B1 yang nyata). Stage 1 hanya seed 0.
  Hasil lengkap dan interpretasi: jurnal Project (bagian 3, 4, 7).
- Belum: benchmark Jetson, ekspor ONNX 12 kelas, Bab 4-5.
- Naskah ada di Skripsi_Madha.docx (Bab 1-3 draft, Bab 4 menunggu hasil, Bab 5 belum).

## Aturan kerja
- Smoke test 1 fold + uji ekspor ONNX sebelum training 5-fold apa pun (sudah ada di scripts/run_c12_queue.sh).
- Evaluasi semua varian dengan src/eval/compare_architectures.py (cls macro-F1 dan e2e macro-F1).
- Noise antar-seed ~0.01 macro-F1: selisih lebih kecil dari itu jangan diklaim nyata. Ablation B kini dua seed;
  Stage 1 hanya seed 0, catat sebagai keterbatasan.
- Jangan commit atau push tanpa diminta. Jangan hapus file.
- Ubah satu komponen per ablasi, tahan yang lain, tulis konfigurasi lengkap tiap variasi.
- Tulisan: tanpa em-dash, hindari kata "terbaik/optimal", ikuti struktur bab pedoman.
- Jurnal penelitian (alur, alasan, keputusan) ada di project claude.ai "Skripsi", doc skripsi-jurnal-penelitian.md.

## Jadwal
14 Nov: antrean c12 (baseline Stage 2, single-stage, Stage 1, lalu B1, B3, B4) semalaman.
15-16 Nov: evaluasi 12 kelas, seed 1, B1 sampai B5 selesai (dua seed). Berikutnya: ekspor ONNX 12 kelas, benchmark Jetson.
17 Nov: minta kepastian tanggal Jetson dari Bu Ika.
18-19 Nov: B6, ekspor ONNX 12 kelas, benchmark Jetson FP16 (batch 1 dan 16, minimal 3 sesi per model).
20 Nov: batas eksperimen.
21-24 Nov: Bab 4. 25-27 Nov: Bab 5, naskah final. 28 Nov - 3 Des: slide dan latihan sidang. 4 Des: sidang.
