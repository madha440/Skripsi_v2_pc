#!/usr/bin/env bash
# Menunggu antrean training c12 selesai ("SEMUA SELESAI" di logs/c12/status.log), lalu menjalankan evaluasi gabungan
# 12 kelas untuk baseline, B1, B3, B4 (compare_architectures.py) dan terakhir bootstrap berpasangan.
# Aman dibiarkan menunggu semalaman. Berhenti sendiri bila antrean GAGAL atau status.log tidak berubah > 25 menit.
# Jalankan di jendela Git Bash KEDUA (jendela antrean tetap terbuka):  bash scripts/run_c12_eval.sh
# Log: logs/c12/eval_status.log, logs/c12/eval_<nama>.log. Tidak mengubah hasil training.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe}
LOGDIR=${LOGDIR:-logs/c12}
export YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p "$LOGDIR"
Q=$LOGDIR/status.log
E=$LOGDIR/eval_status.log
echo "$(date -Is) menunggu antrean training selesai" >> "$E"
while true; do
  last=$(tail -n 1 "$Q" 2>/dev/null)
  case "$last" in
    *"SEMUA SELESAI"*) break ;;
    *GAGAL*) echo "$(date -Is) antrean training GAGAL, evaluasi dibatalkan: $last" >> "$E"; exit 3 ;;
  esac
  age=$(( $(date +%s) - $(stat -c %Y "$Q") ))
  if [ "$age" -gt 1500 ]; then echo "$(date -Is) status.log tidak berubah $age detik, antrean tampaknya berhenti. Evaluasi dibatalkan." >> "$E"; exit 4; fi
  sleep 30
done
echo "$(date -Is) antrean selesai, mulai evaluasi" >> "$E"
fail=0
for NAME in compare_c12_s0 compare_c12_B1_s0 compare_c12_B3_s0 compare_c12_B4_s0; do
  echo "$(date -Is) $NAME mulai" >> "$E"
  $PY src/eval/compare_architectures.py --config "configs/$NAME.yaml" > "$LOGDIR/eval_$NAME.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) $NAME GAGAL rc=$rc (lihat $LOGDIR/eval_$NAME.log)" >> "$E"; fail=1; else echo "$(date -Is) $NAME selesai" >> "$E"; fi
done
if [ $fail -ne 0 ]; then echo "$(date -Is) ada compare yang gagal, bootstrap dilewati" >> "$E"; exit 5; fi
$PY -I src/eval/paired_bootstrap_c12.py > "$LOGDIR/eval_bootstrap.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "$(date -Is) bootstrap GAGAL rc=$rc (lihat $LOGDIR/eval_bootstrap.log)" >> "$E"; exit $rc; fi
echo "$(date -Is) SEMUA EVALUASI SELESAI (results/compare/paired_bootstrap_c12_summary.csv)" >> "$E"
