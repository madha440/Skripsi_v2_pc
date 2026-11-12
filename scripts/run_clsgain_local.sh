#!/usr/bin/env bash
# 5-fold gain loss klasifikasi lokal: config a (2x) lalu b (4x), seed 0. Satu subproses per fold, log di logs/clsgain/.
# Berhenti di error pertama. Setelah tiap config: agregasi 5 fold lalu compare_architectures.py.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe
export YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1
mkdir -p logs/clsgain
S=logs/clsgain/status.log
for v in a b; do
  CFG=configs/single_stage_mtl_clsgain_$v.yaml
  NAME=mtl_head_wloss_clsgain_${v}_640_s0
  for k in 0 1 2 3 4; do
    echo "$(date -Is) $v fold $k mulai" >> $S
    $PY src/single_stage/train_single_stage_clsgain.py --config "$CFG" --folds $k > "logs/clsgain/${NAME}_fold${k}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date -Is) $v fold $k GAGAL rc=$rc" >> $S; exit $rc; fi
    cp "results/single_stage/${NAME}.csv" "results/single_stage/${NAME}_fold${k}_partial.csv"
    echo "$(date -Is) $v fold $k selesai" >> $S
  done
  $PY src/single_stage/train_single_stage_clsgain.py --config "$CFG" > "logs/clsgain/${NAME}_aggregate.log" 2>&1 || { echo "$(date -Is) $v agregasi GAGAL" >> $S; exit 1; }
  $PY src/eval/compare_architectures.py --config configs/compare_clsgain_${v}_s0.yaml > "logs/clsgain/compare_clsgain_${v}_s0.log" 2>&1 || { echo "$(date -Is) $v compare GAGAL" >> $S; exit 1; }
  echo "$(date -Is) $v SELESAI (results/compare/compare_clsgain_${v}_s0_summary.csv)" >> $S
done
echo "$(date -Is) SEMUA SELESAI" >> $S
