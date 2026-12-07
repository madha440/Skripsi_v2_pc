#!/usr/bin/env bash
# B5 (Stage 2 + fitur luas sel), 12 kelas, seed 1, 5 fold. Perkiraan GPU: sekitar 60 menit.
# Metrik yang dihasilkan: Stage 2 saja (crop dari box GT), dibandingkan dengan baseline Stage 2 c12 seed 0
# (results/stage2/gtjitter_w96_s224_ls01_s0_c12.csv). Evaluasi e2e menunggu integrasi box prediksi Stage 1.
# Jalankan di Git Bash:  bash scripts/run_c12_B5_s1.sh     Log: logs/c12_B5_s1/status.log
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe}
LOGDIR=${LOGDIR:-logs/c12_B5_s1}
export YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p "$LOGDIR"
S=$LOGDIR/status.log
SCRIPT=src/stage2/train_stage2_area.py
CFG=configs/stage2_c12_B5_area_s1.yaml
NAME=$(grep -m1 '^name:' "$CFG" | awk '{print $2}')
for k in 0 1 2 3 4; do
  grep -q '^nc: 12' "data/chula_v8/folds/fold_$k/data.yaml" || { echo "$(date -Is) data fold_$k bukan 12 kelas, berhenti" | tee -a "$S"; exit 2; }
done
for k in 0 1 2 3 4; do
  echo "$(date -Is) B5 ($NAME) fold $k mulai" >> "$S"
  $PY "$SCRIPT" --config "$CFG" --folds $k >> "$LOGDIR/${NAME}_fold${k}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) B5 fold $k GAGAL rc=$rc" >> "$S"; exit $rc; fi
  P="results/stage2/${NAME}_fold${k}_partial.csv"
  [ -f "results/stage2/${NAME}.csv" ] && [ ! -f "$P" ] && cp "results/stage2/${NAME}.csv" "$P"
  echo "$(date -Is) B5 fold $k selesai" >> "$S"
done
$PY "$SCRIPT" --config "$CFG" > "$LOGDIR/${NAME}_aggregate.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "$(date -Is) B5 agregasi GAGAL rc=$rc" >> "$S"; exit $rc; fi
echo "$(date -Is) SEMUA SELESAI (results/stage2/${NAME}.csv)" >> "$S"
