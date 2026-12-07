#!/usr/bin/env bash
# Bangun engine TensorRT model c12 di Jetson AGX Xavier (JetPack 5.1.3, TensorRT 8.5.2).
# Presisi lewat variabel PREC: fp16 (default, nama engine tanpa akhiran) atau fp32 (akhiran _fp32).
# Jalankan dari ~/fadhilr_skripsi:
#   nohup bash build_engines.sh > logs/build_all.log 2>&1 &
#   PREC=fp32 nohup bash build_engines.sh > logs/build_fp32.log 2>&1 &
#   tail -f logs/build_all.log
# Engine yang sudah ada dilewati, jadi aman dijalankan ulang.
set -uo pipefail

TRT=/usr/src/tensorrt/bin/trtexec
ON=onnx/onnx_c12
EN=engines
LG=logs
mkdir -p "$EN" "$LG"
PREC=${PREC:-fp16}
case "$PREC" in
  fp16) SUF="";      FLAGS=(--fp16) ;;
  fp32) SUF="_fp32"; FLAGS=() ;;
  *) echo "PREC harus fp16 atau fp32"; exit 1 ;;
esac
echo "presisi: $PREC"

build() {  # build <nama_engine> <file_onnx> [opsi trtexec tambahan]
  local name=$1$SUF onnx=$2; shift 2
  if [ -f "$EN/$name.engine" ]; then
    echo "[lewati] $name (engine sudah ada)"
    return
  fi
  echo "[$(date +%H:%M:%S)] build $name ..."
  if "$TRT" --onnx="$ON/$onnx" --saveEngine="$EN/$name.engine" "${FLAGS[@]}" \
        --memPoolSize=workspace:2048 "$@" > "$LG/build_$name.log" 2>&1; then
    echo "[$(date +%H:%M:%S)]   OK  $(du -h "$EN/$name.engine" | cut -f1)"
  else
    echo "[$(date +%H:%M:%S)]   GAGAL, 20 baris terakhir $LG/build_$name.log:"
    tail -20 "$LG/build_$name.log"
  fi
}

# YOLO: ONNX sudah batch tetap (1 atau 16)
build stage1_c12_b1      stage1_c12_s0_b1.onnx
build stage1_c12_b16     stage1_c12_s0_b16.onnx
build single_c12_b1      single_c12_s0_b1.onnx
build single_c12_b16     single_c12_s0_b16.onnx
[ "$PREC" = fp16 ] && build single_c12_B1_b1 single_c12_B1_s0_b1.onnx   # arsitektur sama dengan baseline

# Stage 2: ONNX batch dinamis, engine dibuat per batch tetap (1, 16, 80 ~ sel per gambar)
for b in 1 16 80; do
  s="input:${b}x3x224x224"
  build "stage2_c12_b$b" stage2_c12_s0.onnx --minShapes="$s" --optShapes="$s" --maxShapes="$s"
done

# Stage 2 untuk pipeline end-to-end: normalisasi + resize di dalam graf, batch dinamis 1-160
build stage2_c12_pre_dyn stage2_c12_s0_pre.onnx \
  --minShapes=win:1x96x96x3 --optShapes=win:96x96x96x3 --maxShapes=win:160x96x96x3

echo "[$(date +%H:%M:%S)] selesai."
ls -lh "$EN"
