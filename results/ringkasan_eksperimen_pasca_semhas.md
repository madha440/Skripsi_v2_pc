# Ringkasan Eksperimen Peningkatan Metrik Pasca-Semhas (Chula RBC-12, 12 Kelas, Seed 0)

Eksperimen ini menguji dua strategi pelatihan baru dan penyesuaian pascaproses (`nms_iou 0.55` + `s2_tta`) pada dataset **Chula RBC-12 (12 kelas, 170 citra, 14.090 sel)** tanpa menimpa hasil baseline skripsi sebelumnya. Kriteria kelulusan dari uji Fold 0 ke 5-fold penuh adalah kenaikan `e2e_macro_f1` melebihi noise antar-seed (`> 0,01`) terhadap baseline `compare_c12_B1_s0_perfold.csv`.

---

## 1. Uji Skrining Fold 0 (Fase 2 vs Fase 3A vs Baseline)

- **Fase 2 (`s2_c12_softmask_crt_s0`)**: Stage 2 `MobileNetV3-Small` dengan *soft-masking* latar belakang (`alpha_bg = 0,25`, `mask_dilate = 3`) + *Decoupled Classifier Re-training* (cRT, 35 epoch S1 + 15 epoch cRT).
  - Evaluasi terisolasi pada GT mask (Fold 0 test, 2.923 sel): `acc = 0,8580`, `bal_acc = 0,7346`, `macro_f1 = 0,7325`, `weighted_f1 = 0,8588` (cRT menaikkan `val macro-F1` S1 dari `0,718` ke `0,7359`).
- **Fase 3A (`mtl_head_wloss_640_s0_c12_B6_aug`)**: Single-stage MTL `YOLO11n-seg` dengan augmentasi geometri sel darah merah (`scale = 0.0`, `flipud = 0.5`, `degrees = 180.0`, `erasing = 0.0`, `close_mosaic = 30`).
  - Evaluasi Ultralytics Fold 0 test: `mask_mAP50 = 0,7002`, `mask_mAP50-95 = 0,5439`, `mask_R = 0,6952`.

### Perbandingan End-to-End Fold 0 (`compare_architectures.py`)

| Eksperimen (Fold 0, seed 0) | Konfigurasi Eval | Two-Stage `e2e_macro_f1` | Delta vs Base TS (`0,6278`) | Single-Stage `e2e_macro_f1` | Delta vs Base SS B1 (`0,6088`) | Status (> 0,01) |
|---|---|---:|---:|---:|---:|---|
| Baseline (`compare_c12_B1_s0`) | `nms=0.70`, no TTA | `0,6278` | — | `0,6088` | — | Baseline |
| Fase 1 (`compare_c12_B1_s0_fase1`) | `nms=0.55`, `s2_tta=true` | `0,6341` | `+0,0063` | `0,6100` | `+0,0012` | Di bawah ambang |
| Fase 2 + 3A (`compare_c12_fase2_3A_s0`) | `nms=0.70`, no TTA | `0,6161` | `-0,0117` | **`0,6238`** | **`+0,0150`** | **3A Lolos** / 2 Gagal |
| Fase 2 + 3A (`compare_c12_fase2_3A_s0_nms055_tta`) | `nms=0.55`, `s2_tta=true` | `0,6125` | `-0,0153` | **`0,6246`** | **`+0,0158`** | **3A Lolos** / 2 Gagal |

**Analisis Skrining Fold 0:**
1. **Fase 2 (`softmask + cRT`) tidak lolos ke 5-fold**: meskipun pada masker GT terisolasi `macro-F1` melonjak ke `0,7325`, pada evaluasi end-to-end `cls_macro_f1` justru turun menjadi `0,6817` (`e2e_macro_f1 = 0,6161`, turun `-0,0117` dari baseline `0,6278`). Penurunan ini mengindikasikan *domain gap* antara masker poligon GT saat pelatihan Stage 2 dan masker prediksi Stage 1 saat inferensi end-to-end, serta pergeseran kalibrasi probabilitas pasca-cRT pada skor gabungan `conf * p_max`.
2. **Fase 3A (`B6_aug`) lolos ke 5-fold penuh**: `e2e_macro_f1` naik **`+0,0150`** pada protokol standar (`0,6088 -> 0,6238`) dan **`+0,0158`** pada `nms_iou 0.55` (`0,6088 -> 0,6246`), disertai lonjakan `mAP50` dari `0,5645` menjadi `0,5903` (`+0,0258`).

---

## 2. Hasil 5-Fold Penuh Fase 3A (`mtl_head_wloss_640_s0_c12_B6_aug`)

Pelatihan 5-fold penuh (`results/single_stage/mtl_head_wloss_640_s0_c12_B6_aug.csv`) menghasilkan rata-rata Ultralytics test:
- `mask_mAP50`: **`0,6971 ± 0,0270`** (naik dari baseline single-stage `0,643`)
- `mask_mAP50-95`: **`0,5460 ± 0,0242`** (naik dari baseline single-stage `0,509`)
- `mask_P`: `0,6617 ± 0,0313`, `mask_R`: `0,6736 ± 0,0316`

### A. Evaluasi End-to-End 5-Fold Gabungan — Protokol Standar (`nms_iou 0.7`, tanpa TTA)

Perbandingan langsung pada protokol evaluasi yang identik (`compare_c12_s0`, `compare_c12_B1_s0`, dan `compare_c12_B6_aug_s0`):

| Model (5-fold gabungan, seed 0) | `mAP50` (12 cls) | `mAP50-95` (12 cls) | `det_f1` | `cls_acc` | `cls_macro_f1` | `e2e_acc` | `e2e_macro_f1` | Selisih vs Two-Stage (CI 95%) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Single-stage dasar (`compare_c12_s0`) | `0,5232` | `0,4430` | `0,9063` | `0,8374` | `0,6541` | `0,7746` | `0,5837` | `-0,0664` (`[+0,0490, +0,0837]`) |
| Single-stage `B1` (`compare_c12_B1_s0`) | `0,5666` | `0,4808` | `0,9037` | `0,8441` | `0,7081` | `0,7713` | `0,6246` | `-0,0255` (`[+0,0108, +0,0403]`) |
| **Single-stage `B6_aug` (`compare_c12_B6_aug_s0`)** | **`0,5903`** | **`0,5047`** | `0,8946` | **`0,8626`** | **`0,7323`** | `0,7708` | **`0,6418`** | **`-0,0082`** (`[-0,0067, +0,0249]`) |
| Two-stage baseline (`compare_c12_B6_aug_s0`) | `0,5973` | `0,5106` | `0,9187` | `0,8491` | `0,7267` | `0,7970` | `0,6500` | — |

**Temuan Utama 5-Fold Protokol Standar:**
- **Kenaikan nyata di atas noise antar-seed**: Single-stage `B6_aug` menaikkan `e2e_macro_f1` sebesar **`+0,0172`** terhadap `B1` (`0,6246 -> 0,6418`) dan **`+0,0581`** terhadap single-stage dasar (`0,5837 -> 0,6418`).
- **Jarak terhadap two-stage tidak lagi signifikan secara statistik (CI 95% memuat nol)**: Selisih `two_stage - single_stage (B6_aug)` menyempit menjadi **`+0,0082`** dengan CI 95% **`[-0,0067, +0,0249]`** (`P(two > single) = 0,860`).
- **Klasifikasi sel yang terdeteksi (`cls_macro_f1`)**: Single-stage `B6_aug` (`0,7323`, `cls_acc = 0,8626`) sudah melampaui two-stage (`0,7267`, `cls_acc = 0,8491`). Sisa keunggulan tipis two-stage pada `e2e_macro_f1` terutama berasal dari recall deteksi sel (`det_recall = 0,9387` vs `0,8936`, karena `tau` single-stage yang terpilih pada valid fold lebih tinggi, yaitu `0,55–0,80`).

### B. Evaluasi End-to-End 5-Fold Gabungan — Varian `nms_iou 0.55` + `s2_tta`

Perbandingan `compare_c12_B6_aug_s0_nms055_tta` (5-fold gabungan):

| Model (5-fold, `nms_iou=0.55`, `s2_tta=true`) | `mAP50` (12 cls) | `mAP50-95` (12 cls) | `det_f1` | `cls_macro_f1` | `e2e_macro_f1` | Delta vs Protokol Standar |
|---|---:|---:|---:|---:|---:|---:|
| Two-stage baseline + `nms 0.55` + `s2_tta` | `0,6146` | `0,5246` | `0,9236` | `0,7280` | **`0,6566`** | `+0,0066` (naik di 5/5 fold) |
| Single-stage `B6_aug` + `nms 0.55` | `0,5902` | `0,5046` | `0,9002` | `0,7239` | `0,6397` | `-0,0021` |

- Selisih `two_stage (nms055+tta) - single_stage (B6_aug+nms055)`: **`+0,0169`**, CI 95% `[+0,0029, +0,0322]`, `P(two > single) = 0,984`.
- Efek `s2_tta` + `nms_iou 0.55` cukup konsisten menaikkan two-stage (`mAP50` naik `+0,0173`, `e2e_macro_f1` naik `+0,0066` di seluruh 5 fold), namun menambah beban inferensi Stage 2 hingga 4x lipat jika diterapkan di edge.

### C. Rincian Per Fold (`e2e_macro_f1`, Protokol Standar `nms_iou 0.7`)

| Fold | Two-Stage Base | Single-Stage `B1` | Single-Stage `B6_aug` | Delta `B6_aug - B1` |
|---:|---:|---:|---:|---:|
| 0 | `0,6278` | `0,6088` | `0,6238` | `+0,0150` |
| 1 | `0,6438` | `0,6187` | `0,6209` | `+0,0022` |
| 2 | `0,6516` | `0,6137` | `0,6343` | `+0,0206` |
| 3 | `0,6485` | `0,6195` | `0,6532` | `+0,0337` |
| 4 | `0,6328` | `0,6137` | `0,6168` | `+0,0031` |
| **Pooled 5-fold** | **`0,6500`** | **`0,6246`** | **`0,6418`** | **`+0,0172`** |

Single-stage `B6_aug` unggul atas `B1` di **5 dari 5 fold**, dan bahkan melampaui two-stage pada Fold 3 (`0,6532` vs `0,6485`).

### D. Rincian Per Kelas (`e2e F1`, 5-Fold Protokol Standar)

| Kelas | Support | Two-Stage Base | Single-Stage `B1` | Single-Stage `B6_aug` | Delta `B6_aug - B1` |
|---|---:|---:|---:|---:|---:|
| `Burr` | 332 | `0,6312` | `0,5723` | `0,5966` | `+0,0243` |
| `Eliptocyte` | 989 | `0,8976` | `0,8631` | `0,8680` | `+0,0049` |
| `Hypochromia` | 391 | `0,5248` | `0,4717` | `0,4833` | `+0,0116` |
| `Macrocyte` | 167 | `0,5584` | `0,4924` | **`0,6174`** | **`+0,1250`** |
| `Microcyte` | 184 | `0,3466` | `0,4769` | `0,4030` | `-0,0739` |
| `Normal` | 4.915 | `0,8070` | `0,7888` | `0,7866` | `-0,0022` |
| `Ovalocyte` | 1.607 | `0,7772` | `0,7574` | `0,7915` | `+0,0341` |
| `Schistocyte` | 355 | `0,4399` | `0,4632` | `0,4659` | `+0,0027` |
| `Spherocyte` | 1.939 | `0,8239` | `0,8151` | `0,8312` | `+0,0161` |
| `Stomatocyte` | 1.614 | `0,8210` | `0,7774` | `0,7953` | `+0,0179` |
| `Target` | 1.479 | `0,8235` | `0,8184` | `0,8048` | `-0,0136` |
| `Teardrop` | 118 | `0,3493` | `0,1981` | **`0,2581`** | **`+0,0600`** |

Kenaikan terbesar `B6_aug` terjadi pada kelas minoritas yang sensitif terhadap orientasi dan oklusi: `Macrocyte` (`+0,1250`), `Teardrop` (`+0,0600`), `Ovalocyte` (`+0,0341`), dan `Burr` (`+0,0243`).

---

## 3. Daftar Berkas Konfigurasi & Keluaran Baru

- Konfigurasi evaluasi:
  - `configs/compare_c12_fase2_3A_s0.yaml`
  - `configs/compare_c12_fase2_3A_s0_nms055_tta.yaml`
  - `configs/compare_c12_B6_aug_s0.yaml`
  - `configs/compare_c12_B6_aug_s0_nms055_tta.yaml`
- Hasil pelatihan & evaluasi:
  - `results/stage2/s2_c12_softmask_crt_s0*.{csv,json}` (Fold 0)
  - `results/single_stage/mtl_head_wloss_640_s0_c12_B6_aug*.{csv,json}` (5-fold penuh)
  - `results/compare/compare_c12_fase2_3A_s0*.{csv,json}` (Fold 0)
  - `results/compare/compare_c12_fase2_3A_s0_nms055_tta*.{csv,json}` (Fold 0)
  - `results/compare/compare_c12_B6_aug_s0*.{csv,json}` (5-fold penuh)
  - `results/compare/compare_c12_B6_aug_s0_nms055_tta*.{csv,json}` (5-fold penuh)

---

## 4. Validasi Seed 1 & *Paired Bootstrap* 2-Seed (`B6_aug`)

Eksperimen `B6_aug` dijalankan ulang pada *seed* 1 (`configs/single_stage_mtl_c12_B6_aug_s1.yaml`, 5-fold penuh, durasi 47 menit 10 detik di RTX 3060) setelah *smoke test* `smoke_ss_b6_s1` lulus dan `args.yaml` terverifikasi identik dengan *seed* 0 selain nilai `seed`.

### A. Rata-rata Ultralytics Test (5-Fold, *Seed* 1)
- `mask_mAP50`: **`0,6916 ± 0,0191`** (dibanding *seed* 0: `0,6971 ± 0,0270`)
- `mask_mAP50-95`: **`0,5400 ± 0,0158`** (dibanding *seed* 0: `0,5460 ± 0,0242`)
- `mask_P`: `0,6476 ± 0,0258`, `mask_R`: `0,6728 ± 0,0314`
- Parameter & GFLOPs: `3,034M` / `10,84 GFLOPs` (arsitektur identik dengan *single-stage* dasar dan `B1`).

### B. Evaluasi End-to-End (`compare_c12_B6_aug_s1`, Protokol Standar `nms_iou 0,70`)

| Model (5-fold gabungan) | `seed 0` `e2e_macro_f1` | `seed 1` `e2e_macro_f1` | Rata-rata 2 seed |
|---|---:|---:|---:|
| *Single-stage* dasar (`compare_c12_{s0,s1}`) | `0,5837` | `0,5903` | `0,5870` |
| *Single-stage* `B1` (`compare_c12_B1_{s0,s1}`) | `0,6246` | `0,6154` | `0,6200` |
| ***Single-stage* `B6_aug` (`compare_c12_B6_aug_{s0,s1}`)** | **`0,6418`** | **`0,6386`** | **`0,6402`** |
| *Two-stage* dasar (`compare_c12_{s0,s1}`) | `0,6500` | `0,6528` | `0,6514` |

### C. *Paired Bootstrap* 2-Seed (1.000 *resample*, `paired_bootstrap_c12_B6_summary.csv`)

Seluruh CI per sistem (8 sistem) cocok hingga 4 desimal dengan berkas `*_summary.csv` masing-masing.

| Pasangan | `delta_s0` | `delta_s1` | Rata-rata 2 seed | CI 95% | Memuat nol? | Tanda sama? |
|---|---:|---:|---:|---|---|---|
| `B6_aug` − *Single-stage* dasar | `+0,0581` | `+0,0483` | **`+0,0532`** | `[+0,0367, +0,0691]` | Tidak | Ya |
| `B6_aug` − *Single-stage* `B1` (`scale=0`) | `+0,0172` | `+0,0231` | **`+0,0202`** | `[+0,0099, +0,0303]` | Tidak | Ya |
| *Two-stage* dasar − `B6_aug` | `+0,0082` | `+0,0142` | **`+0,0112`** | `[+0,0000, +0,0231]` | Tidak (batas bawah `0,0000`) | Ya |
| *Two-stage* dasar − *Single-stage* `B1` | `+0,0255` | `+0,0374` | `+0,0314` | `[+0,0204, +0,0433]` | Tidak | Ya |

**Temuan Utama 2-Seed:**
- Peningkatan `B6_aug` atas `B1` konsisten di kedua *seed* (`+0,0172` / `+0,0231`, rata-rata **`+0,0202`**) dengan CI 95% `[+0,0099, +0,0303]` tidak memuat nol.
- Secara total, `B6_aug` menutup sekitar **82,6%** selisih awal antara *two-stage* dan *single-stage* dasar (`+0,0532` dari `+0,0644`).
- Sisa selisih *two-stage* terhadap `B6_aug` menyusut menjadi **`+0,0112`** (tepat di batas *noise* antar-*seed* `~0,01` dan batas bawah CI 95% tepat di `+0,0000`).

### D. Berkas Baru Validasi Seed 1
- `configs/single_stage_mtl_c12_B6_aug_s1.yaml`
- `configs/smoke_ss_b6_s1.yaml`
- `configs/compare_c12_B6_aug_s1.yaml`
- `src/eval/paired_bootstrap_c12_B6.py`
- `results/single_stage/mtl_head_wloss_640_s1_c12_B6_aug*.{csv,json}`
- `results/compare/compare_c12_B6_aug_s1*.{csv,json}`
- `results/compare/paired_bootstrap_c12_B6_summary.csv`
