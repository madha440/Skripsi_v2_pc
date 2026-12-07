#!/usr/bin/env bash
# Benchmark engine TensorRT c12 (PREC=fp16 default, atau PREC=fp32) di Jetson AGX Xavier dengan trtexec.
# Protokol: 3 sesi per engine, urutan berselang (sesi 1 semua engine, lalu sesi 2, lalu sesi 3)
# supaya efek panas tidak menumpuk di satu model. Tiap sesi: warm-up 2 s, ukur 30 s.
# tegrastats dicatat 3 s sebelum (idle) dan selama sesi (RAM, daya).
# Jalankan dari ~/fadhilr_skripsi (tanpa sudo):
#   nohup bash bench.sh > logs/bench_all.log 2>&1 &
#   PREC=fp32 nohup bash bench.sh > logs/bench_fp32.log 2>&1 &
#   tail -f logs/bench_all.log
set -uo pipefail

TRT=/usr/src/tensorrt/bin/trtexec
EN=engines
PREC=${PREC:-fp16}
case "$PREC" in fp16) SUF="" ;; fp32) SUF="_fp32" ;; *) echo "PREC harus fp16 atau fp32"; exit 1 ;; esac
OUT=results/bench$SUF
mkdir -p "$OUT"

ENGINES=(stage1_c12_b1 stage1_c12_b16 single_c12_b1 single_c12_b16
         stage2_c12_b1 stage2_c12_b16 stage2_c12_b80)
[ "$PREC" = fp16 ] && ENGINES+=(single_c12_B1_b1)
ENGINES=("${ENGINES[@]/%/$SUF}")
RUNS=3
WARMUP_MS=2000
DURATION_S=30
COOLDOWN_S=10

# catat kondisi perangkat
{
  echo "tanggal: $(date -Iseconds)"
  cat /proc/device-tree/model; echo
  cat /etc/nv_tegra_release
  nvpmodel -q 2>/dev/null || echo "nvpmodel -q butuh sudo (catat manual: MAXN)"
  echo "presisi: $PREC"
  echo "protokol: runs=$RUNS warmup_ms=$WARMUP_MS duration_s=$DURATION_S cooldown_s=$COOLDOWN_S"
} > "$OUT/env.txt"

for r in $(seq 1 $RUNS); do
  for e in "${ENGINES[@]}"; do
    if [ ! -f "$EN/$e.engine" ]; then
      echo "[lewati] $e (engine tidak ada)"
      continue
    fi
    tag="${e}_r${r}"
    echo "[$(date +%H:%M:%S)] sesi $r/$RUNS  $e"
    tegrastats --interval 500 > "$OUT/${tag}_idle.tegra" 2>&1 &
    TP=$!; sleep 3; kill $TP 2>/dev/null; wait $TP 2>/dev/null
    tegrastats --interval 500 > "$OUT/${tag}_run.tegra" 2>&1 &
    TP=$!
    "$TRT" --loadEngine="$EN/$e.engine" --warmUp=$WARMUP_MS --duration=$DURATION_S \
           --exportTimes="$OUT/${tag}_times.json" > "$OUT/${tag}.log" 2>&1 \
      || echo "   GAGAL, lihat $OUT/${tag}.log"
    kill $TP 2>/dev/null; wait $TP 2>/dev/null
    grep -E "Throughput|GPU Compute Time: min" "$OUT/${tag}.log" | sed 's/^/   /'
    sleep $COOLDOWN_S
  done
done

echo "[$(date +%H:%M:%S)] benchmark selesai. Ringkas dengan:"
echo "   python parse_bench.py $OUT"
