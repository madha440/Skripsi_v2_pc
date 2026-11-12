#!/usr/bin/env bash
# Lanjutan clsgain: (1) b seed 0 fold 1 resume + fold 2-4 + compare, (2) a seed 1, (3) b seed 1, masing-masing 5 fold lalu compare.
# Satu proses GPU pada satu waktu. Berhenti di error pertama. Log di logs/clsgain/, status di logs/clsgain/status.log.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe
export YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1
S=logs/clsgain/status.log
run_cfg() {  # $1=v $2=seed $3=folds...
  v=$1; seed=$2; shift 2
  if [ "$seed" = 0 ]; then CFG=configs/single_stage_mtl_clsgain_$v.yaml; CMP=configs/compare_clsgain_${v}_s0.yaml; else CFG=configs/single_stage_mtl_clsgain_${v}_s1.yaml; CMP=configs/compare_clsgain_${v}_s1.yaml; fi
  NAME=mtl_head_wloss_clsgain_${v}_640_s${seed}
  for k in "$@"; do
    echo "$(date -Is) $v s$seed fold $k mulai/lanjut" >> $S
    $PY src/single_stage/train_single_stage_clsgain.py --config "$CFG" --folds $k > "logs/clsgain/${NAME}_fold${k}_r.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date -Is) $v s$seed fold $k GAGAL rc=$rc" >> $S; exit $rc; fi
    cp "results/single_stage/${NAME}.csv" "results/single_stage/${NAME}_fold${k}_partial.csv"
    echo "$(date -Is) $v s$seed fold $k selesai" >> $S
  done
  $PY src/single_stage/train_single_stage_clsgain.py --config "$CFG" > "logs/clsgain/${NAME}_aggregate.log" 2>&1 || { echo "$(date -Is) $v s$seed agregasi GAGAL" >> $S; exit 1; }
  $PY src/eval/compare_architectures.py --config "$CMP" > "logs/clsgain/compare_clsgain_${v}_s${seed}.log" 2>&1 || { echo "$(date -Is) $v s$seed compare GAGAL" >> $S; exit 1; }
  echo "$(date -Is) $v s$seed SELESAI (compare selesai)" >> $S
}
run_cfg b 0 1 2 3 4
run_cfg a 1 0 1 2 3 4
run_cfg b 1 0 1 2 3 4
echo "$(date -Is) SEMUA SELESAI (rest)" >> $S
