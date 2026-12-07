#!/usr/bin/env bash
# Sisa Ablation B (12 kelas): B3 seed 1, B4 seed 1 (Stage 2), B2 seed 0 dan seed 1 (single-stage, HSV off),
# lalu evaluasi gabungan (compare_c12_B3_s1, B4_s1, B2_s0, B2_s1) dan bootstrap berpasangan (dua seed).
# Perkiraan GPU: B3 sekitar 40 menit, B4 sekitar 60, B2 sekitar 55 per seed, evaluasi sekitar 20: total sekitar 3 jam 50 menit.
# Satu jendela Git Bash:  bash scripts/run_c12_ablB_rest.sh     Log: logs/c12_ablB/status.log
# Bisa dijalankan ulang (fold selesai dilewati, _partial.csv tidak ditimpa). Jangan edit skrip training/config selama jalan.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe}
LOGDIR=${LOGDIR:-logs/c12_ablB}
export YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p "$LOGDIR"
S=$LOGDIR/status.log
for k in 0 1 2 3 4; do
  grep -q '^nc: 12' "data/chula_v8/folds/fold_$k/data.yaml" || { echo "$(date -Is) data fold_$k bukan 12 kelas, berhenti" | tee -a "$S"; exit 2; }
done
# format: tag|skrip|config|folder_hasil
JOBS=(
  "B3_s1|src/stage2/train_stage2.py|configs/stage2_c12_B3_nocolor_s1.yaml|stage2"
  "B2_s0|src/single_stage/train_single_stage.py|configs/single_stage_mtl_c12_B2_nohsv.yaml|single_stage"
  "B2_s1|src/single_stage/train_single_stage.py|configs/single_stage_mtl_c12_B2_nohsv_s1.yaml|single_stage"
  "B4_s1|src/stage2/train_stage2.py|configs/stage2_c12_B4_nojitter_s1.yaml|stage2"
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
    # Pengaman B2: pastikan HSV benar-benar nol di args.yaml yang ditulis Ultralytics
    if [ "$k" = "0" ] && [[ "$TAG" == B2_* ]]; then
      A=$(find "runs/$RES/$NAME" -name args.yaml 2>/dev/null | head -n 1)
      if [ -n "$A" ]; then
        if grep -Eq '^hsv_(h|s|v): 0(\.0)?$' "$A" && ! grep -Eq '^hsv_(h|s|v): [0-9.]*[1-9]' "$A"; then echo "$(date -Is) $TAG args.yaml cek HSV nol: OK ($A)" >> "$S"
        else echo "$(date -Is) $TAG args.yaml HSV TIDAK nol ($A), berhenti" >> "$S"; exit 6; fi
      else echo "$(date -Is) $TAG args.yaml tidak ditemukan, cek manual" >> "$S"; fi
    fi
    echo "$(date -Is) $TAG fold $k selesai" >> "$S"
  done
  $PY "$SCRIPT" --config "$CFG" > "$LOGDIR/${NAME}_aggregate.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) $TAG agregasi GAGAL rc=$rc" >> "$S"; exit $rc; fi
  echo "$(date -Is) $TAG SELESAI (results/$RES/${NAME}.csv)" >> "$S"
done
echo "$(date -Is) TRAINING SELESAI, mulai evaluasi" >> "$S"
fail=0
for NAME in compare_c12_B3_s1 compare_c12_B4_s1 compare_c12_B2_s0 compare_c12_B2_s1; do
  echo "$(date -Is) eval $NAME mulai" >> "$S"
  $PY src/eval/compare_architectures.py --config "configs/$NAME.yaml" > "$LOGDIR/eval_$NAME.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) eval $NAME GAGAL rc=$rc (lihat $LOGDIR/eval_$NAME.log)" >> "$S"; fail=1; else echo "$(date -Is) eval $NAME selesai" >> "$S"; fi
done
if [ $fail -ne 0 ]; then echo "$(date -Is) ada compare yang gagal, bootstrap dilewati" >> "$S"; exit 5; fi
$PY -I src/eval/paired_bootstrap_c12_ablB.py > "$LOGDIR/eval_bootstrap_ablB.log" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "$(date -Is) bootstrap GAGAL rc=$rc (lihat $LOGDIR/eval_bootstrap_ablB.log)" >> "$S"; exit $rc; fi
echo "$(date -Is) SEMUA SELESAI (results/compare/paired_bootstrap_c12_ablB_summary.csv)" >> "$S"
