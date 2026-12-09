# Komparasi Kinerja Arsitektur Two-Stage dan Single-Stage Multi-Task Learning Berbasis TensorRT untuk Klasifikasi Morfologi Sel Darah Merah pada Edge AI

Repositori kode, konfigurasi eksperimen, evaluasi statistik, dan skrip benchmark TensorRT untuk skripsi Sarjana Elektronika dan Instrumentasi (Elins), Universitas Gadjah Mada.

- **Penulis:** Fadhil Ramadhani (`22/503358/PA/21627`)
- **Pembimbing:** Ika Candradewi, S.Si., M.Cs.

## Ringkasan Penelitian
Penelitian ini membandingkan dua paradigma arsitektur *deep learning* untuk deteksi, segmentasi instans, dan klasifikasi **12 kelas morfologi sel darah merah (SDM)** pada dataset **Chula RBC-12** (170 citra poligon manual, 14.090 sel, *5-fold cross-validation*):

1. **Two-Stage Pipeline:** Stage 1 `YOLO11n-seg` (1 kelas `"sel"`, `imgsz 640`) diikuti crop jendela tetap `96x96 px` (diubah ke `224x224`) dan Stage 2 `MobileNetV3-Small` (*pretrained* ImageNet, *label smoothing* `0,1`, bobot kelas `1/sqrt(n_c)`).
2. **Single-Stage MTL:** `YOLO11n-seg` 12 kelas dengan cabang klasifikasi (`cv3`, mode `extend`) diperkuat blok residual `Conv 3x3` berinisialisasi identitas serta *weighted BCE* (`pos_weight = min((n_maks/n_c)^0,5, 10)`).

Kedua arsitektur diekspor ke ONNX (opset 17), dioptimasi dengan **TensorRT FP32 dan FP16**, serta diuji pada **NVIDIA Jetson AGX Xavier 32 GB** (JetPack 5.1.3, TensorRT 8.5.2.2, mode `MAXN`).

## Hasil Utama (12 Kelas)
- **Akurasi End-to-End (rata-rata 5 fold, 2 seed):** Two-stage mencapai *macro-F1* **0,651** dibanding single-stage dasar **0,587** (selisih **+0,064**, CI 95% `[+0,050; +0,080]`).
- **Ablasi Berbasis Data (B1 sampai B5):** Mematikan augmentasi skala pada single-stage (`B1`, `scale: 0.0`) menaikkan *macro-F1* sebesar **+0,033** (~51% dari selisih awal), terutama pada `Macrocyte` dan `Microcyte`. Setelah perbandingan dibuat setara, two-stage tetap unggul **+0,031** (CI 95% `[+0,020; +0,043]`). Ablasi `B2` sampai `B5` tidak menunjukkan efek nyata.
- **Efisiensi Jetson AGX Xavier (FP16, end-to-end 33 citra uji fold 0):**
  - **Two-stage FP16:** latensi rata-rata `76,7 ms` (p95 `98,3 ms`), kontinu 10 menit `13,6 FPS`, daya `20,5 W`, energi `1.504 mJ/citra`, suhu GPU maks `40,5 C`, RAM puncak `2,6 GB`.
  - **Single-stage FP16:** latensi rata-rata `54,8 ms` (p95 `68,6 ms`), kontinu 10 menit `18,6 FPS`, daya `11,6 W`, energi `627 mJ/citra`, suhu GPU maks `35,0 C`, RAM puncak `2,6 GB`.
  - FP16 mempercepat inferensi model sekitar **1,8x** dibanding FP32 dengan perubahan *macro-F1* paling banyak **0,003**.
  - **Kriteria kebutuhan sistem (6 *hard constraint*):** single-stage memenuhi **4/6** kriteria, two-stage memenuhi **3/6** kriteria.

## Struktur Repositori
```text
skripsi_tal_v2/
├── AGENTS.md                 # Panduan utama proyek dan konvensi kerja
├── .agents/rules/            # Aturan terpisah: penelitian.md & penulisan-skripsi.md
├── configs/                  # Konfigurasi YAML eksperimen (akhiran _c12 untuk 12 kelas)
├── docs/                     # Freeze versi pustaka lingkungan Python
├── jetson/                   # Pembangunan engine TensorRT, trtexec, dan benchmark e2e
├── results/                  # Keluaran CSV, JSON, dan log benchmark (13 kelas & 12 kelas)
├── scripts/                  # Skrip antrean pelatihan dan evaluasi
└── src/
    ├── data/                 # Statistik dataset, penghapusan Uncategorized, pembagian 5-fold
    ├── stage1/               # Pelatihan YOLO11n-seg 1 kelas
    ├── stage2/               # Pelatihan MobileNetV3-Small, MobileNetV4, dan ablasi B5
    ├── single_stage/         # Pelatihan YOLO11n-seg MTL, CBAM, dan cls-gain
    ├── eval/                 # Evaluasi gabungan e2e, confusion matrix, dan paired bootstrap
    └── export/               # Ekspor ONNX (opset 17 untuk TensorRT 8.5)
```

## Lingkungan & Reproduksi Singkat
- **PC Pelatihan:** Windows 11, RTX 3060 12 GB, Python 3.11.9, PyTorch 2.11.0 (CUDA 12.8), Ultralytics 8.4.177, `timm` 1.0.31 (lihat `docs/env_skripsi_freeze_ultralytics_8.4.177.txt`).
- **Jetson:** JetPack 5.1.3 (L4T R35.5.0), TensorRT 8.5.2.2, CUDA 11.4, Python 3.8.

```bash
# Pelatihan 5-fold (12 kelas)
python src/stage1/train_stage1.py --config configs/stage1_c12.yaml
python src/stage2/train_stage2.py --config configs/stage2_c12.yaml
python src/single_stage/train_single_stage.py --config configs/single_stage_mtl_c12.yaml

# Evaluasi gabungan end-to-end & paired bootstrap
python src/eval/compare_architectures.py --config configs/compare_c12_s0.yaml
python src/eval/paired_bootstrap_c12_seeds.py
python src/eval/paired_bootstrap_c12_ablB.py

# Ekspor ONNX 12 kelas (opset 17)
python src/export/export_onnx_c12.py
```

*Catatan: Dataset mentah (`data/`), bobot model (`runs/`, `*.pt`, `*.onnx`, `*.engine`), dan berkas cache prediksi (`*.pkl`) tidak disertakan di repositori.*
