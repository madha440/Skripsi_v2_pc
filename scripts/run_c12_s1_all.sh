#!/usr/bin/env bash
# Seed 1 (12 kelas, Uncategorized dihapus): training single-stage baseline, single-stage B1 (scale off) dan Stage 2 baseline,
# 5 fold masing-masing, lalu evaluasi gabungan (compare_c12_s1, compare_c12_B1_s1) dan bootstrap berpasangan 2 seed.
# Stage 1 tidak dilatih ulang (tetap seed 0, runs/stage1/baseline_640_s0_c12). Perkiraan GPU: sekitar 3 jam.
# Satu jendela Git Bash saja. Jalankan:  bash scripts/run_c12_s1_all.sh
# Bisa dijalankan ulang: fold yang sudah punya hasil dilewati oleh skrip training; salinan _partial.csv tidak ditimpa.
# Jangan edit skrip training/config selama ini berjalan. Hentikan: Ctrl+C.
# Log: logs/c12_s1/status.log, <nama>_fold<k>.log, eval_*.log. Hasil 13 kelas dan seed 0 tidak disentuh.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe}
LOGDIR=${LOGDIR:-logs/c12_s1}
export YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p "$LOGDIR"
S=$LOGDIR/status.log

for k in 0 1 2 3 4; do
  grep -q '^nc: 12' "data/chula_v8/folds/fold_$k/data.yaml" || { echo "$(date -Is) data fold_$k bukan 12 kelas, berhenti" | tee -a "$S"; exit 2; }
done
[ -f runs/stage1/baseline_640_s0_c12/fold_0/weights/best.pt ] || [ -d runs/stage1/baseline_640_s0_c12 ] || { echo "$(date -Is) Stage 1 c12 seed 0 tidak ditemukan, berhenti" | tee -a "$S"; exit 2; }

# format: tag|skrip|config|folder_hasil
JOBS=(
  "singlebase_s1|src/single_stage/train_single_stage.py|configs/single_stage_mtl_c12_s1.yaml|single_stage"
  "B1_s1|src/single_stage/train_single_stage.py|configs/single_stage_mtl_c12_B1_noscale_s1.yaml|single_stage"
  "s2base_s1|src/stage2/train_stage2.py|configs/stage2_c12_s1.yaml|stage2"
)

for J in "${JOBS[@]}"; do
  IFS='|' read -r TAG SCRIPT CFG RES <<< "$J"
  NAME=$(grep -m1 '^name:' "$CFG" | awk '{print $2}')
  for k in 0 1 2 3 4; do
    echo "$(date -Is) $TAG ($NAME) fold $k mulai" >> "$S"
    $PY "$SCRIPT" --config "$CFG" --folds $k >> "$LOGDIR/${NAME}_fold${k}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date -Is) $TAG fold $k GAGAL rc=$rc" >> "$S"; exit $rc; fi
    P="results/$RES/${NAME}_fold${k}_partial.csv"
    [ -f "results/$RES/${NAME}.csv" ] && [ ! -f "$P" ] && cp "results/$RES/${NAME}.csv" "$P"
    echo "$(date -Is) $TAG fold $k selesai" >> "$S"
  done
  $PY "$SCRIPT" --config "$CFG" > "$LOGDIR/${NAME}_aggregate.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) $TAG agregasi GAGAL rc=$rc" >> "$S"; exit $rc; fi
  echo "$(date -Is) $TAG SELESAI (results/$RES/${NAME}.csv)" >> "$S"
done
echo "$(date -Is) TRAINING SELESAI, mulai evaluasi" >> "$S"

fail=0
for NAME in compare_c12_s1 compare_c12_B1_s1; do
  echo "$(date -Is) eval $NAME mulai" >> "$S"
  $PY src/eval/compare_architectures.py --config "configs/$NAME.yaml" > "$LOGDIR/eval_$NAME.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) eval $NAME GAGAL rc=$rc (lihat $LOGDIR/eval_$NAME.log)" >> "$S"; fail=1; else echo "$(date -Is) eval $NAME selesai" >> "$S"; fi
done
if [ $fail -ne 0 ]; then echo "$(date -Is) ada compare yang gagal, bootstrap dilewati" >> "$S"; exit 5; fi
$PY -I src/eval/paired_bootstrap_c12_seeds.py > "$LOGDIR/eval_bootstrap_seeds.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "$(date -Is) bootstrap 2 seed GAGAL rc=$rc (lihat $LOGDIR/eval_bootstrap_seeds.log)" >> "$S"; exit $rc; fi
echo "$(date -Is) SEMUA SELESAI (results/compare/paired_bootstrap_c12_seeds_summary.csv)" >> "$S"
