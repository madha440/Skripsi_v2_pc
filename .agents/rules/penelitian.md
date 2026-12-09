---
description: Aturan metodologi, status eksperimen, angka terverifikasi, dan batasan penelitian skripsi (Chula RBC-12 12 kelas, Ablation B, Jetson AGX Xavier). Baca saat menganalisis hasil, menulis kode/evaluasi, atau memverifikasi angka eksperimen.
trigger: model_decision
---

# Aturan Penelitian & Fakta Terverifikasi

## Status & Alur Cerita Utama ("Alur Lurus")
Eksperimen pelatihan dan benchmark Jetson untuk skripsi **sudah dibekukan** (selesai 7 Des 2026). Seluruh pembahasan mengikuti satu alur lurus tiga langkah tanpa cabang spekulatif:
1. **RM1 (Akurasi end-to-end)**: Two-stage (`YOLO11n-seg` 1 kelas + `MobileNetV3-Small` crop tetap 96 px ke 224 px) lebih akurat daripada single-stage MTL (`YOLO11n-seg` + blok residual Conv 3x3 berinisialisasi identitas + BCE berbobot `pos_weight = min((n_maks/n_c)^0.5, 10)`).
2. **RM2 (Penyebab selisih)**: Sekitar separuh (51%) selisih awal berasal dari augmentasi skala bawaan Ultralytics (`scale 0.5`) pada single-stage yang mengaburkan ciri ukuran (`Macrocyte`, `Microcyte`). Setelah skala dimatikan (`B1`), two-stage tetap unggul.
3. **RM3 (Biaya edge)**: Pada Jetson AGX Xavier (TensorRT FP16, mode `MAXN`), two-stage sekitar 1,4x lebih lambat dan 2,4x lebih boros energi per citra (energi dinamis 3,8x) dibanding single-stage.

## Dataset & Protokol Evaluasi
- **Chula RBC-12 (12 kelas)**: 170 citra (640x640 fit), 14.090 sel (`Normal` 4.915, `Spherocyte` 1.939, `Stomatocyte` 1.614, `Ovalocyte` 1.607, `Target` 1.479, `Eliptocyte` 989, `Hypochromia` 391, `Schistocyte` 355, `Burr` 332, `Microcyte` 184, `Macrocyte` 167, `Teardrop` 118). Rasio ketidakseimbangan 41,7x (`Normal`/`Teardrop`).
- **Kelas `Uncategorized` dihapus total** (66 sel pada 28 file label) pada versi 12 kelas (`_c12`). Jangan membandingkan langsung hasil 13 kelas dengan 12 kelas.
- **5-fold CV** (`MultilabelStratifiedKFold`, seed 42): iterasi `i` memakai fold `i` sebagai uji, `(i+1) mod 5` sebagai validasi (early stopping & pemilihan ambang `tau`), dan 3 fold sisanya sebagai latih.
- **Seed & ambang klaim**: Stage 2 dan single-stage memakai 2 seed (0 dan 1); Stage 1 memakai seed 0 (dicatat sebagai keterbatasan). Noise antar-seed sekitar 0,01 macro-F1; selisih di bawah batas ini tidak diklaim nyata.
- **Uji statistik**: paired bootstrap 1.000 resample atas citra uji (CI 95%) untuk akurasi; Wilcoxon signed-rank (`alpha = 0,05`) untuk latensi per citra.

## Angka Kunci Terverifikasi (12 Kelas)
- **Komponen (seed 0)**: Stage 1 mask mAP50 `0,986`, mAP50-95 `0,794`, P `0,953`, R `0,964`. Stage 2 (box GT) macro-F1 `0,696` (seed 1: `0,693`). Single-stage mask mAP50 `0,643`, mAP50-95 `0,509`.
- **Perbandingan utama e2e macro-F1 (seed 0 / seed 1 / rata-rata)**:
  - Two-stage: `0,6500` / `0,6528` (rata-rata `0,651`)
  - Single-stage dasar: `0,5837` / `0,5903` (rata-rata `0,587`)
  - Selisih two-stage - single dasar: `+0,066` / `+0,063`, rata-rata `+0,064`, CI 95% `[+0,050; +0,080]`
  - Single-stage `B1` (`scale 0.0`): `0,6246` / `0,6154`; selisih `B1` - dasar `+0,041` / `+0,025`, rata-rata `+0,033`, CI `[+0,018; +0,047]`
  - Selisih two-stage - single `B1`: `+0,026` / `+0,037`, rata-rata `+0,031`, CI `[+0,020; +0,043]`
- **Ablasi lain (selisih rata-rata dua seed)**: `B2` (tanpa HSV single-stage) `+0,009` (CI memuat 0); `B3` (tanpa ColorJitter Stage 2) `-0,012`; `B4` (tanpa jitter crop Stage 2) `-0,001`; `B5` (fitur luas sel Stage 2, box GT) `+0,007` (tidak konsisten); `C4` (kalibrasi post-hoc Stage 2) tidak menaikkan macro-F1.
- **Ablation A (13 kelas, Lampiran A saja)**: CBAM neck, cls-gain 2x/4x, YOLO11m, MobileNetV4.

## Angka Kunci Jetson AGX Xavier (FP32 & FP16, Fold 0 Seed 0)
- **Model saja (`trtexec`, GPU compute, rata-rata 3 sesi)**: FP32 -> FP16: Stage 1 b1 `12,21 -> 6,65 ms` (`1,84x`); single b1 `13,21 -> 7,17 ms` (`1,84x`); Stage 2 b80 `28,66 -> 16,07 ms` (`1,78x`); two-stage gabungan `40,86 -> 22,72 ms` (`1,80x`).
- **End-to-end 60 s (`fp16_r2` & `fp32`, 33 citra uji, batch 1)**:
  - Two-stage FP32 / FP16: latensi `94,8` / `76,7 ms`, p95 `123,6` / `98,3 ms`, FPS `10,41` / `13,21`, daya `23,7` / `19,7 W`, energi `2.278` / `1.488 mJ` (dinamis `1.570` / `911 mJ`), e2e macro-F1 `0,629` / `0,626`.
  - Single-stage FP32 / FP16: latensi `56,4` / `54,8 ms`, p95 `68,9` / `68,6 ms`, FPS `17,86` / `18,14`, daya `13,5` / `11,3 W`, energi `758` / `624 mJ` (dinamis `341` / `242 mJ`), e2e macro-F1 `0,550` / `0,550`.
  - Dampak FP16 pada e2e macro-F1 `<= 0,003`. Wilcoxon latensi: `p = 2,3e-10` (33/33 citra).
- **Uji termal kontinu 10 menit (`fp16_termal`, dipakai pada tabel hard constraint)**:
  - Two-stage FP16: `13,6 FPS` (p95 `98,6 ms`), daya `20,5 W`, energi `1.504 mJ`, suhu GPU maks `40,5 C`, RAM RSS puncak `2,6 GB` (`2.646 MB`).
  - Single-stage FP16: `18,6 FPS` (p95 `68,3 ms`), daya `11,6 W`, energi `627 mJ`, suhu GPU maks `35,0 C`, RAM RSS puncak `2,6 GB` (`2.598 MB`).
- **Hard constraint (ambang sempro apa adanya)**: macro-F1 `>= 0,75` (keduanya gagal), throughput `>= 15 FPS` (two-stage gagal, single lolos), latensi p95 `<= 200 ms` (lolos), RAM `<= 6 GB` (lolos), energi `<= 500 mJ` (keduanya gagal), suhu GPU `<= 80 C` (lolos). Skor: single-stage 4/6, two-stage 3/6.

## Pengaman Eksperimen (Jika Ada Revisi Pasca-Semhas)
- Jalankan smoke test 1 fold + uji ekspor ONNX sebelum training 5-fold penuh.
- Ubah satu komponen per ablasi, periksa `args.yaml` aktual, dan evaluasi selalu lewat `src/eval/compare_architectures.py`.
- INT8, `jetson_clocks`/DVFS, `B6`, TTA, dan cRT tidak dikerjakan pada lingkup ini; masukkan sebagai saran penelitian lanjutan.
