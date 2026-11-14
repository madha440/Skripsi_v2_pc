#!/usr/bin/env bash
# Antrean training 12 kelas (Uncategorized dihapus), seed 0, 5 fold, berurutan di satu GPU.
# Pola sama dengan run_cbam_neck_local.sh: satu subproses per fold, berhenti di error pertama.
# Bisa dijalankan ulang: fold yang sudah punya best.pt dilewati, job yang selesai dilewati lagi dengan cepat.
#
# Urutan: smoke test 3 skrip (1 fold, 2 epoch) -> baseline Stage 2 -> baseline single-stage -> baseline Stage 1
#         -> B1 (single-stage, scale off) -> B3 (Stage 2, ColorJitter off) -> B4 (Stage 2, jitter box off)
# Log dan status: logs/c12/status.log. Hasil lama (13 kelas) tidak disentuh: semua run memakai akhiran _c12.
# Jalankan dari Git Bash:  bash scripts/run_c12_queue.sh
# Hentikan di tengah: Ctrl+C. B4 paling boleh dilewati (hapus barisnya dari daftar JOBS di bawah).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-/c/Users/user/.virtualenvs/skr_tal_v2/Scripts/python.exe}
LOGDIR=${LOGDIR:-logs/c12}
export YOLO_AUTOINSTALL=false PYTHONUNBUFFERED=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
mkdir -p "$LOGDIR"
S=$LOGDIR/status.log

# Pengaman: data harus sudah 12 kelas
for k in 0 1 2 3 4; do
  grep -q '^nc: 12' "data/chula_v8/folds/fold_$k/data.yaml" || { echo "$(date -Is) data fold_$k bukan 12 kelas, berhenti" | tee -a "$S"; exit 2; }
done

# format: tag|skrip|config|folder_hasil
JOBS=(
  "s2base|src/stage2/train_stage2.py|configs/stage2_c12.yaml|stage2"
  "singlebase|src/single_stage/train_single_stage.py|configs/single_stage_mtl_c12.yaml|single_stage"
  "s1base|src/stage1/train_stage1.py|configs/stage1_c12.yaml|stage1"
  "B1|src/single_stage/train_single_stage.py|configs/single_stage_mtl_c12_B1_noscale.yaml|single_stage"
  "B3|src/stage2/train_stage2.py|configs/stage2_c12_B3_nocolor.yaml|stage2"
  "B4|src/stage2/train_stage2.py|configs/stage2_c12_B4_nojitter.yaml|stage2"
)

# 1. Smoke test: 1 fold, 2 epoch, nama smoke_c12_<tag>. Satu saja yang gagal -> semuanya berhenti.
for J in "${JOBS[@]:0:3}"; do
  IFS='|' read -r TAG SCRIPT CFG RES <<< "$J"
  echo "$(date -Is) smoke $TAG mulai" >> "$S"
  $PY "$SCRIPT" --config "$CFG" --folds 0 --epochs 2 --name "smoke_c12_$TAG" > "$LOGDIR/smoke_$TAG.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) smoke $TAG GAGAL rc=$rc (lihat $LOGDIR/smoke_$TAG.log)" >> "$S"; exit $rc; fi
  echo "$(date -Is) smoke $TAG lolos" >> "$S"
done

# 2. Training 5 fold + agregasi
for J in "${JOBS[@]}"; do
  IFS='|' read -r TAG SCRIPT CFG RES <<< "$J"
  NAME=$(grep -m1 '^name:' "$CFG" | awk '{print $2}')
  for k in 0 1 2 3 4; do
    echo "$(date -Is) $TAG ($NAME) fold $k mulai" >> "$S"
    $PY "$SCRIPT" --config "$CFG" --folds $k >> "$LOGDIR/${NAME}_fold${k}.log" 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then echo "$(date -Is) $TAG fold $k GAGAL rc=$rc" >> "$S"; exit $rc; fi
    [ -f "results/$RES/${NAME}.csv" ] && cp "results/$RES/${NAME}.csv" "results/$RES/${NAME}_fold${k}_partial.csv"
    echo "$(date -Is) $TAG fold $k selesai" >> "$S"
  done
  $PY "$SCRIPT" --config "$CFG" > "$LOGDIR/${NAME}_aggregate.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then echo "$(date -Is) $TAG agregasi GAGAL rc=$rc" >> "$S"; exit $rc; fi
  echo "$(date -Is) $TAG SELESAI (results/$RES/${NAME}.csv)" >> "$S"
done
echo "$(date -Is) SEMUA SELESAI" >> "$S"
