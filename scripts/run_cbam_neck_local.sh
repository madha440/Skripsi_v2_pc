#!/usr/bin/env bash
# 5-fold CBAM neck lokal, seed 0 lalu seed 1, satu subproses per fold (log per fold di logs/cbam_neck/).
# Berhenti di fold pertama yang error. Jalankan ulang untuk melanjutkan (fold selesai dilewati, fold terputus di-resume).
# Setelah semua fold satu seed selesai, satu pemanggilan tanpa --folds membentuk CSV agregat 5 fold.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe
export YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1
mkdir -p logs/cbam_neck
S=logs/cbam_neck/status.log
for seed in 0 1; do
  if [ "$seed" = 0 ]; then CFG=configs/single_stage_mtl_cbam_neck.yaml; else CFG=configs/single_stage_mtl_cbam_neck_s1.yaml; fi
  NAME=$(grep -m1 '^name:' "$CFG" | awk '{print $2}')
  for k in 0 1 2 3 4; do
    echo "$(date -Is) seed $seed fold $k mulai" >> $S
    $PY src/single_stage/train_single_stage_cbam.py --config "$CFG" --folds $k > "logs/cbam_neck/${NAME}_fold${k}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date -Is) seed $seed fold $k GAGAL rc=$rc" >> $S; exit $rc; fi
    cp "results/single_stage/${NAME}.csv" "results/single_stage/${NAME}_fold${k}_partial.csv"
    echo "$(date -Is) seed $seed fold $k selesai" >> $S
  done
  $PY src/single_stage/train_single_stage_cbam.py --config "$CFG" > "logs/cbam_neck/${NAME}_aggregate.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) seed $seed agregasi GAGAL rc=$rc" >> $S; exit $rc; fi
  echo "$(date -Is) seed $seed SELESAI (agregat: results/single_stage/${NAME}.csv)" >> $S
done
echo "$(date -Is) SEMUA SELESAI" >> $S
