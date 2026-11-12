#!/usr/bin/env bash
# 5-fold Stage 2 MobileNetV4-Conv-Small, tiga seed berurutan (s0, s1, s2), satu subproses per fold.
# Bisa dijalankan ulang: fold yang sudah punya best.pt dilewati latihnya (train_stage2_mnv4.py melewati training bila best.pt ada);
# fold yang terputus tidak punya best.pt (skrip Stage 2 hanya menyimpan best.pt di akhir fold) sehingga diulang dari awal.
# Nama run per seed terpisah dari V3 (gtjitter_w96_s224_ls01_mnv4_s{0,1,2}). Berhenti di error pertama.
# Salinan per fold: results/stage2/<name>_fold<k>_partial.csv (menyimpan train_sec/best_epoch/val_macro_f1).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe
export PYTHONUNBUFFERED=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p logs/stage2_mnv4
S=logs/stage2_mnv4/status.log
for seed in 0 1 2; do
  if [ "$seed" = 0 ]; then CFG=configs/stage2_inp224_ls01_mnv4.yaml; else CFG=configs/stage2_inp224_ls01_mnv4_s$seed.yaml; fi
  NAME=gtjitter_w96_s224_ls01_mnv4_s$seed
  for k in 0 1 2 3 4; do
    echo "$(date -Is) seed $seed fold $k mulai" >> $S
    $PY src/stage2/train_stage2_mnv4.py --config "$CFG" --folds $k >> "logs/stage2_mnv4/${NAME}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date -Is) seed $seed fold $k GAGAL rc=$rc" >> $S; exit $rc; fi
    cp "results/stage2/${NAME}.csv" "results/stage2/${NAME}_fold${k}_partial.csv"
    echo "$(date -Is) seed $seed fold $k selesai" >> $S
  done
  # agregasi 5 fold (semua fold sudah punya best.pt, tidak ada training; menghasilkan CSV, OOF, dan per-kelas gabungan)
  $PY src/stage2/train_stage2_mnv4.py --config "$CFG" >> "logs/stage2_mnv4/${NAME}_aggregate.log" 2>&1 || { echo "$(date -Is) seed $seed agregasi GAGAL" >> $S; exit 1; }
  echo "$(date -Is) seed $seed SELESAI (results/stage2/${NAME}.csv)" >> $S
done
echo "$(date -Is) SEMUA SELESAI" >> $S
