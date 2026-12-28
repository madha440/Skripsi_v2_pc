# Komparasi Arsitektur Two-Stage dan Single-Stage Multi-Task Learning Berbasis TensorRT untuk Klasifikasi Morfologi Sel Darah Merah pada Edge AI

Repositori kode, konfigurasi eksperimen, evaluasi statistik (*paired bootstrap* & *Wilcoxon signed-rank*), figur analisis, dan skrip benchmark TensorRT untuk skripsi Sarjana Elektronika dan Instrumentasi (Elins), Universitas Gadjah Mada.

- **Penulis:** Fadhil Ramadhani (`22/503358/PA/21627`)
- **Pembimbing:** Ika Candradewi, S.Si., M.Cs.
- **Dataset:** Chula RBC-12 (170 citra beranotasi poligon manual, 14.090 sel, **12 kelas** morfologi, rasio ketidakseimbangan 41,7×, *5-fold iterative stratification*)
- **Target Edge:** NVIDIA Jetson AGX Xavier 32 GB (JetPack 5.1.3 / L4T R35.5.0, TensorRT 8.5.2.2, CUDA 11.4, mode `MAXN`)

---

## Ringkasan Arsitektur

Penelitian ini membandingkan dua paradigma *deep learning* untuk deteksi, segmentasi instans, dan klasifikasi **12 kelas morfologi sel darah merah (SDM)** secara *end-to-end*:

1. **Two-Stage Pipeline**
   - **Stage 1:** `YOLO11n-seg` satu kelas (`"sel"`, 2,86 juta parameter, 9,9 GFLOPs pada `640×640`).
   - **Crop Jendela Tetap:** potongan `96×96 px` berpusat di kotak deteksi lalu diubah ke `224×224 px` (menjaga skala relatif diameter sel untuk `Macrocyte` dan `Microcyte`).
   - **Stage 2:** `MobileNetV3-Small` (*pretrained* ImageNet, *label smoothing* `0,1`, bobot kelas `1/sqrt(n_c)`). Pada *deployment* TensorRT, praproses *resize* + normalisasi disematkan ke graf ONNX (*dynamic batch* `1–160`) agar dieksekusi di GPU.
2. **Single-Stage MTL**
   - `YOLO11n-seg` 12 kelas (3,03 juta parameter, 10,84 GFLOPs) dengan dua modifikasi pada cabang klasifikasi (`cv3`, skala P3/P4/P5): blok residual `Conv 3×3` berinisialisasi identitas dan *weighted BCE* (`pos_weight = min((n_maks / n_c)^0,5, 10)`).

---

## Hasil Utama (12 Kelas, 5-Fold × 2 Seed)

### 1. Akurasi End-to-End & Ablasi Berbasis Data

| Model (5-fold, 2 seed) | Seed 0 | Seed 1 | Rata-rata | Selisih vs Two-Stage (CI 95%) |
|---|---:|---:|---:|---|
| **Two-stage baseline** | `0,6500` | `0,6528` | **`0,6514`** | Acuan |
| **Single-stage MTL dasar** | `0,5837` | `0,5903` | `0,5870` | `−0,0644` (`[−0,080; −0,050]`) |
| **Single-stage `B1` (`scale=0,0`)** | `0,6246` | `0,6154` | `0,6200` | `−0,0314` (`[−0,0433; −0,0204]`) |
| **Single-stage `B6_aug` (geometri)** | `0,6418` | `0,6386` | **`0,6402`** | `−0,0112` (`[−0,0231; −0,0000]`) |

- **Penyebab selisih utama (`B1`):** Sekitar **51%** selisih awal berasal dari augmentasi skala bawaan Ultralytics (`±50%`) pada *single-stage* yang mengaburkan ciri ukuran `Macrocyte` dan `Microcyte`. Penonaktifan skala menaikkan *single-stage* sebesar **`+0,033`** (CI 95% `[+0,018; +0,047]`).
- **Penguatan augmentasi geometri (`B6_aug`):** Penonaktifan skala & *random erasing*, rotasi penuh `180°`, *flip* vertikal, dan `close_mosaic=30` menaikkan *single-stage* ke **`0,6402`** (menutup **82,6%** selisih awal tanpa menambah parameter maupun GFLOPs).

![Perbandingan kualitatif end-to-end](results/figures/skripsi_v2/fig5_perbandingan_kualitatif_e2e.png)

### 2. Ablasi Faktorial 2×2 Komponen Single-Stage MTL

Untuk memisahkan kontribusi blok residual `Conv 3×3` dan *weighted BCE* terhadap `YOLO11n-seg` standar pada konfigurasi dasar:

| Konfigurasi Single-Stage (5-fold, 2 seed) | Param (M) | GFLOPs | Seed 0 | Seed 1 | Rata-rata | Selisih vs Polos (CI 95%) |
|---|---:|---:|---:|---:|---:|---|
| **A0 — `YOLO11n-seg` polos** | 2,86 | 9,87 | `0,5681` | `0,5711` | `0,5696` | Acuan |
| **A1 — + Blok residual saja** | 3,03 | 10,84 | `0,5829` | `0,5583` | `0,5706` | `+0,0010` (`[−0,0082; +0,0097]`, tidak nyata) |
| **A2 — + BCE berbobot saja** | 2,86 | 9,87 | `0,5979` | `0,5885` | **`0,5932`** | **`+0,0236`** (`[+0,0146; +0,0337]`, nyata) |
| **A3 — Single-stage MTL penuh** | 3,03 | 10,84 | `0,5837` | `0,5903` | `0,5870` | **`+0,0174`** (`[+0,0035; +0,0307]`, nyata) |

- Keunggulan *single-stage* MTL atas `YOLO11n-seg` polos bersumber dari **BCE berbobot (`pos_weight`)** (`+0,0236` tanpa tambahan parameter/GFLOPs), sedangkan blok residual `Conv 3×3` saja tidak memberi peningkatan nyata (`+0,0010`).

![Ablasi 2x2 komponen MTL](results/figures/skripsi_v2/fig5_ablasi_mtl_2x2.png)

### 3. Benchmark TensorRT pada NVIDIA Jetson AGX Xavier (Fold 0, Mode `MAXN`)

| Metrik (33 citra uji, batch 1) | Two-Stage FP32 | Two-Stage FP16 | Single-Stage FP32 | Single-Stage FP16 |
|---|---:|---:|---:|---:|
| Latensi rata-rata (ms) | `94,8` | `76,7` | `56,4` | **`54,8`** |
| Latensi p95 (ms) | `123,6` | `98,3` | `68,9` | **`68,6`** |
| Throughput kontinu 60 s (FPS) | `10,41` | `13,21` | `17,86` | **`18,14`** |
| Daya kontinu 60 s (W) | `23,7` | `19,7` | `13,5` | **`11,3`** |
| Energi per citra 60 s (mJ) | `2.278` | `1.488` | `758` | **`624`** |
| Energi dinamis 60 s (mJ) | `1.570` | `911` | `341` | **`242`** |
| Uji termal 600 s: FPS / Energi / Suhu GPU maks | — | `13,6` / `1.504 mJ` / `40,5 °C` | — | **`18,6` / `627 mJ` / `35,0 °C`** |
| Macro-F1 end-to-end fold 0 | `0,629` | `0,626` | `0,550` | `0,550` |

- Presisi **FP16** mempercepat komputasi GPU model sekitar **1,8×** dengan dampak akurasi *end-to-end* `≤ 0,003` (Wilcoxon latensi `p = 2,3 × 10⁻¹⁰`, 33/33 citra).
- **Hard constraint (6 kriteria):** *single-stage* lolos **4/6** (unggul di *throughput* `18,6 ≥ 15 FPS`), *two-stage* lolos **3/6**.

![Rincian latensi pipeline Jetson](results/figures/skripsi_v2/fig5_rincian_latensi_jetson.png)

![Uji termal kontinu 10 menit Jetson](results/figures/skripsi_v2/fig5_uji_termal_10menit_jetson.png)

---

## Struktur Repositori

```text
skripsi_tal_v2/
├── configs/                  # Konfigurasi YAML eksperimen (akhiran _c12 untuk 12 kelas)
├── docs/                     # Freeze versi pustaka lingkungan Python
├── jetson/                   # Pembangunan engine TensorRT, trtexec, dan benchmark e2e
├── results/                  # Keluaran CSV, JSON, log benchmark, dan figur publikasi
├── scripts/                  # Skrip antrean pelatihan dan evaluasi
└── src/
    ├── data/                 # Statistik dataset, penghapusan Uncategorized, pembagian 5-fold
    ├── stage1/               # Pelatihan YOLO11n-seg 1 kelas
    ├── stage2/               # Pelatihan MobileNetV3-Small, MobileNetV4, dan ablasi B5
    ├── single_stage/         # Pelatihan YOLO11n-seg MTL, ablasi 2x2, CBAM, dan cls-gain
    ├── eval/                 # Evaluasi gabungan e2e, confusion matrix, dan paired bootstrap
    ├── export/               # Ekspor ONNX (opset 17 untuk TensorRT 8.5)
    └── viz/                  # Skrip pembuatan figur bergaya publikasi (PNG 600 DPI & SVG)
```

---

## Lingkungan & Reproduksi Singkat

- **PC Pelatihan:** Windows 11, NVIDIA GeForce RTX 3060 12 GB, Python 3.11.9, PyTorch 2.11.0 (CUDA 12.8), Ultralytics 8.4.177, `timm` 1.0.31 (lihat `docs/env_skripsi_freeze_ultralytics_8.4.177.txt`).
- **Jetson AGX Xavier:** JetPack 5.1.3 (L4T R35.5.0), TensorRT 8.5.2.2, CUDA 11.4, Python 3.8.

```bash
# Pelatihan 5-fold (12 kelas)
python src/stage1/train_stage1.py --config configs/stage1_c12.yaml
python src/stage2/train_stage2.py --config configs/stage2_c12.yaml
python src/single_stage/train_single_stage.py --config configs/single_stage_mtl_c12.yaml

# Ablasi 2x2 komponen MTL & B6_aug
python src/single_stage/train_single_stage.py --config configs/single_stage_plain_c12.yaml
python src/single_stage/train_single_stage.py --config configs/single_stage_headonly_c12.yaml
python src/single_stage/train_single_stage.py --config configs/single_stage_wlossonly_c12.yaml
python src/single_stage/train_single_stage.py --config configs/single_stage_mtl_c12_B6_aug.yaml

# Evaluasi gabungan end-to-end & paired bootstrap (2 seed)
python src/eval/compare_architectures.py --config configs/compare_c12_s0.yaml
python src/eval/paired_bootstrap_c12_seeds.py
python src/eval/paired_bootstrap_c12_ablB.py
python src/eval/paired_bootstrap_c12_B6.py
python src/eval/paired_bootstrap_c12_mtl_abl.py

# Ekspor ONNX 12 kelas (opset 17)
python src/export/export_onnx_c12.py
```

*Catatan: Dataset citra mentah (`data/`), bobot model (`runs/`, `*.pt`, `*.onnx`, `*.engine`), dan berkas cache prediksi (`*.pkl`) tidak disertakan pada repositori ini.*
