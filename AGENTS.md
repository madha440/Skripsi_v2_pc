# Skripsi: Komparasi Two-Stage vs Single-Stage MTL Morfologi SDM (Edge AI)

Pemilik: Fadhil Ramadhani (`22/503358/PA/21627`), Elektronika dan Instrumentasi (Elins) UGM. Pembimbing: Ika Candradewi, S.Si., M.Cs.

## Batas Lingkup Proyek
- **Skripsi (`skripsi_tal_v2`)**: hanya mencakup fase v1 dan v2 pada dataset **Chula RBC-12** (170 citra poligon manual, 14.090 sel, **12 kelas** tanpa `Uncategorized`, 5-fold CV) dan optimasi **TensorRT FP32/FP16** pada **NVIDIA Jetson AGX Xavier 32 GB** (mode `MAXN`).
- **Di luar skripsi (jangan dicampur ke repo atau naskah ini)**: projek talasemia Sardjito (`v3`/`v4`) dan projek paper modifikasi YOLO (`ppr_tal_v1`).

## Rujukan Aturan (Baca Sesuai Tugas)
- **Eksperimen, angka terverifikasi, evaluasi, atau perangkat Jetson**: baca [.agents/rules/penelitian.md](.agents/rules/penelitian.md).
- **Menulis, menyunting, atau memeriksa naskah Technical Report, skripsi, PPT, atau artikel jurnal**: baca [.agents/rules/penulisan-skripsi.md](.agents/rules/penulisan-skripsi.md).

## Lingkungan & Struktur Repositori
- **PC lokal (pelatihan & evaluasi)**: Windows 11, RTX 3060 12 GB, venv Python `C:\Users\user\.virtualenvs\skr_tal_v2` (Python 3.11.9, PyTorch 2.11.0+cu128, Ultralytics 8.4.177, `timm` 1.0.31).
- **Perangkat edge**: NVIDIA Jetson AGX Xavier 32 GB via Tailscale (`~/fadhilr_skripsi`, venv `venv_fadhil` `--system-site-packages`, JetPack 5.1.3 / L4T R35.5.0, TensorRT 8.5.2.2, CUDA 11.4, Python 3.8).
- **Folder naskah**: `C:\Users\user\Kuliah\sem 8\Skripsi\` (naskah semhas: `Technical Report Seminar Hasil v2.docx`).
- **Layout repo**:
  - `src/data/` penyiapan data & pembagian 5-fold (`folds_assignment.json`)
  - `src/stage1/`, `src/stage2/`, `src/single_stage/` pelatihan model berbasis config YAML
  - `src/eval/` evaluasi end-to-end (`compare_architectures.py`) dan paired bootstrap (`paired_bootstrap_c12*.py`)
  - `src/export/` ekspor ONNX (`export_onnx_c12.py`, opset 17)
  - `jetson/` pembangunan engine TensorRT, `trtexec`, dan benchmark end-to-end (`e2e_bench.py`)
  - `configs/` konfigurasi YAML (run 12 kelas memakai akhiran `_c12`)
  - `results/` keluaran CSV/JSON/log evaluasi (hasil 13 kelas dan 12 kelas dipisah; jangan menimpa hasil lama)

## Aturan Git, File, dan Komunikasi
- **Remote GitHub**: `https://github.com/madha440/Skripsi_v2_pc.git`.
- **Commit & push**: lakukan commit dan push ke GitHub saat perubahan kode, konfigurasi, atau dokumentasi tuntas. Sebutkan berkas satu per satu saat staging, hindari `force push`, dan laporkan hash commit, pesan, daftar berkas, serta status push.
- **Yang dikecualikan dari Git**: `data/`, `runs/`, `logs/`, `artifacts/`, bobot/model (`*.pt`, `*.onnx`, `*.engine`), berkas besar/sementara (`*.pkl`, `*.zip`, `*.tar.gz`, `results/_partial_backup*`, `exports/jetson_testset_fold0*`).
- **Keamanan berkas**: jangan menghapus berkas tanpa permintaan eksplisit. Setiap selesai membuat atau mengubah berkas di komputer pengguna, cantumkan daftar ringkas berkas yang dibuat/diubah. Jika tidak ada perubahan berkas, langsung lewati bagian daftar tersebut.
- **Komunikasi**: bahasa Indonesia yang jelas dan ringkas. Jangan menanyakan jadwal atau tenggat waktu pengerjaan.
