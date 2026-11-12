# Paket uji Jetson Nano B01 (JetPack 4.6, TensorRT 8.2)

Tujuan: membangun engine TensorRT FP16 dari setiap ONNX dan mengukur latensi serta throughput.
Semua model di-ekspor ONNX opset 12 kecuali `dysample_opset16.onnx` (opset 16).

## Isi paket

| File | Peran | Input -> output |
|---|---|---|
| `stage1_yolo11n_s0.onnx` | Stage 1, YOLO11n-seg 640 (1 kelas) | `images` 1x3x640x640 -> `output0` 1x37x8400, `output1` 1x32x160x160 |
| `stage2_v3_224_s0.onnx` | Stage 2, MobileNetV3-Small 224 | `input` batch x3x224x224 -> `logits` batch x13 (batch dinamis) |
| `stage2_v3_224_s0_meta.json` | Kelas, ukuran input (224), jendela crop (96 px) Stage 2 | |
| `single_stage_baseline_s0.onnx` | Single-stage YOLO11n-seg MTL 13 kelas (baseline) | `images` 1x3x640x640 -> `output0` 1x49x8400, `output1` 1x32x160x160 |
| `single_stage_clsgain_a_s0.onnx` | Single-stage, gain loss klasifikasi 2x | sama dengan baseline |
| `single_stage_cbam_neck_s0.onnx` | Single-stage + CBAM neck | sama dengan baseline |
| `single_stage_11m_s0.onnx` | Single-stage YOLO11m-seg MTL 13 kelas | sama dengan baseline |
| `dysample_opset16.onnx` | Uji dukungan GridSample SAJA (lihat bagian terakhir) | `x` 1x64x40x40 -> `y` 1x64x80x80 |

Semua berasal dari `fold_0/best.pt` seed 0 (Stage 2: run `gtjitter_w96_s224_ls01_s0`). Cek integritas file dengan
`md5sum -c MD5SUMS` bila file MD5SUMS disalin bersama.

## Persiapan di Jetson (sekali)

```bash
sudo nvpmodel -m 0          # mode 10 W (MAXN) pada Nano B01
sudo jetson_clocks          # kunci clock tinggi agar latensi stabil
export TRTEXEC=/usr/src/tensorrt/bin/trtexec
mkdir -p engines logs
```

Catat kondisi uji di awal tiap sesi: `sudo nvpmodel -q`, `jetson_clocks --show`, suhu
(`cat /sys/devices/virtual/thermal/thermal_zone*/temp`), dan kipas. Pastikan Jetson tidak dipakai proses lain
saat mengukur. Nano memiliki RAM 4 GB, jadi workspace dibatasi 1024 MiB (opsi `--workspace` dalam MiB di TensorRT 8.2).

## Perintah per model

Opsi umum: `--fp16` (FP16 saja, tanpa INT8), `--workspace=1024`, `--warmUp=500` (ms pemanasan),
`--duration=10` (detik minimal pengukuran), `--iterations=200` (iterasi minimal), `--avgRuns=100`,
`--percentile=99`, `--exportTimes` (waktu per iterasi, JSON). Perintah di bawah membangun engine
(`--saveEngine`) sekaligus mengukurnya, dan menyimpan seluruh keluaran ke `logs/`.

### Stage 1 (YOLO11n-seg 640)
```bash
$TRTEXEC --onnx=stage1_yolo11n_s0.onnx --fp16 --workspace=1024 \
  --saveEngine=engines/stage1_yolo11n_s0_fp16.engine \
  --warmUp=500 --duration=10 --iterations=200 --avgRuns=100 --percentile=99 \
  --exportTimes=logs/stage1_yolo11n_s0_times.json 2>&1 | tee logs/stage1_yolo11n_s0.log
```

### Stage 2 (MobileNetV3-Small 224; batch dinamis)
Ukur batch 1 (satu sel) dan batch 16 (banyak sel per gambar; sebuah gambar bisa berisi puluhan sel).
Profil batch dinamis dibuat per ukuran.
```bash
for B in 1 16; do
$TRTEXEC --onnx=stage2_v3_224_s0.onnx --fp16 --workspace=1024 \
  --minShapes=input:1x3x224x224 --optShapes=input:${B}x3x224x224 --maxShapes=input:32x3x224x224 \
  --shapes=input:${B}x3x224x224 \
  --saveEngine=engines/stage2_v3_224_s0_fp16_b${B}.engine \
  --warmUp=500 --duration=10 --iterations=200 --avgRuns=100 --percentile=99 \
  --exportTimes=logs/stage2_v3_224_s0_b${B}_times.json 2>&1 | tee logs/stage2_v3_224_s0_b${B}.log
done
```

### Single-stage (baseline, clsgain_a, cbam_neck, 11m)
```bash
for M in single_stage_baseline_s0 single_stage_clsgain_a_s0 single_stage_cbam_neck_s0 single_stage_11m_s0; do
$TRTEXEC --onnx=${M}.onnx --fp16 --workspace=1024 \
  --saveEngine=engines/${M}_fp16.engine \
  --warmUp=500 --duration=10 --iterations=200 --avgRuns=100 --percentile=99 \
  --exportTimes=logs/${M}_times.json 2>&1 | tee logs/${M}.log
done
```
Catatan: `single_stage_11m_s0.onnx` (96,8 MB) lebih berat; bila pembangunan engine gagal karena memori,
turunkan `--workspace` ke 512 atau tutup proses lain, dan catat kegagalannya apa adanya.

Bila engine sudah ada, ukur ulang tanpa membangun (lebih cepat):
```bash
$TRTEXEC --loadEngine=engines/single_stage_baseline_s0_fp16.engine --warmUp=500 --duration=10 --iterations=200 --avgRuns=100 --percentile=99
```

## Mencatat hasil

Dari tiap `logs/<nama>.log`, ambil baris berikut (keluaran trtexec 8.2) ke satu CSV:

- `Throughput: ... qps`
- `Latency: min = ... ms, max = ... ms, mean = ... ms, median = ... ms, percentile(99%) = ... ms`
- `GPU Compute Time: ... mean = ... ms, median = ...` (waktu komputasi GPU murni; utamakan ini untuk perbandingan model)
- `Host Latency` (termasuk transfer data), `Enqueue Time`

Skrip ringkas (jalankan di folder `jetson_pack/`):
```bash
echo "model,throughput_qps,latency_mean_ms,latency_median_ms,gpu_mean_ms,gpu_median_ms" > hasil_trtexec.csv
for f in logs/*.log; do
  n=$(basename $f .log)
  qps=$(grep -m1 "Throughput:" $f | sed -E 's/.*Throughput: ([0-9.]+) qps.*/\1/')
  lat=$(grep -m1 -E "^\[.*\] Latency:" $f)
  lm=$(echo "$lat" | sed -E 's/.*mean = ([0-9.]+) ms.*/\1/'); ld=$(echo "$lat" | sed -E 's/.*median = ([0-9.]+) ms.*/\1/')
  gpu=$(grep -m1 "GPU Compute Time:" $f)
  gm=$(echo "$gpu" | sed -E 's/.*mean = ([0-9.]+) ms.*/\1/'); gd=$(echo "$gpu" | sed -E 's/.*median = ([0-9.]+) ms.*/\1/')
  echo "$n,$qps,$lm,$ld,$gm,$gd" >> hasil_trtexec.csv
done
cat hasil_trtexec.csv
```
Ulangi tiap model minimal 3 kali (sesi terpisah) dan laporkan rata-rata serta simpangan baku. Pola bacaan
`Latency:` pada log trtexec bisa sedikit berbeda antarversi; bila `sed` tidak cocok, salin angka secara manual dari log.
Simpan juga `logs/*.log` dan `*_times.json` sebagai bukti mentah.

Latensi pipeline dua tahap = Stage 1 (satu gambar) + Stage 2 (jumlah sel per gambar, dengan batch sesuai)
ditambah praproses/pascaproses di luar trtexec; trtexec hanya mengukur inferensi mesin. Bandingkan dengan
single-stage hanya setelah menyamakan cakupan pengukuran.

## `dysample_opset16.onnx`: bukan untuk benchmark

File ini hanya untuk membuktikan apakah TensorRT 8.2 di JetPack 4.6 mendukung operator `GridSample`
(DySample memakai `grid_sample`; operator itu baru ada di ONNX opset 16 dan tidak ada di opset 12).
Hasil yang diharapkan: parsing gagal dengan pesan operator tidak didukung (kemungkinan besar), atau berhasil.
Cukup jalankan pembangunan dan catat pesan galat atau keberhasilannya, TANPA mengukur latensi:
```bash
$TRTEXEC --onnx=dysample_opset16.onnx --fp16 --workspace=1024 --saveEngine=engines/dysample_opset16_fp16.engine 2>&1 | tee logs/dysample_opset16_build.log
grep -iE "GridSample|grid_sample|unsupported|not supported|error|Assertion" logs/dysample_opset16_build.log
```
Salin baris galat apa adanya ke laporan. Dengan keputusan lingkup, DySample tidak dilanjutkan; hasil ini hanya
dicatat sebagai temuan kompatibilitas.

## Tambahan: Stage 2 MobileNetV4-Conv-Small (`stage2_mnv4_224_imagenet_headrandom.onnx`)

Backbone `mobilenetv4_conv_small.e2400_r224_in1k` (timm) berbobot ImageNet, head Linear 13 kelas diinisialisasi acak
(BUKAN model terlatih; hanya untuk mengukur kompatibilitas dan latensi). Opset 12, input `input` batch x3x224x224,
output `logits` batch x13, batch dinamis. Ukur dengan pola yang sama seperti Stage 2 V3:
```bash
for B in 1 16; do
$TRTEXEC --onnx=stage2_mnv4_224_imagenet_headrandom.onnx --fp16 --workspace=1024 \
  --minShapes=input:1x3x224x224 --optShapes=input:${B}x3x224x224 --maxShapes=input:32x3x224x224 \
  --shapes=input:${B}x3x224x224 --saveEngine=engines/stage2_mnv4_224_fp16_b${B}.engine \
  --warmUp=500 --duration=10 --iterations=200 --avgRuns=100 --percentile=99 \
  --exportTimes=logs/stage2_mnv4_224_b${B}_times.json 2>&1 | tee logs/stage2_mnv4_224_b${B}.log
done
```
Latensi tidak bergantung pada nilai bobot, jadi hasilnya berlaku juga untuk model terlatih dengan arsitektur yang sama.
