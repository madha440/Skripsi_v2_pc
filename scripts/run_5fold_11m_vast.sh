#!/usr/bin/env bash
# Jalankan dari ROOT proyek (folder hasil unzip), idealnya di dalam tmux:
#   tmux new -s mtl11m
#   bash scripts/run_5fold_11m_vast.sh
# Dijalankan ulang dengan perintah yang sama = melanjutkan (fold selesai dilewati, fold terputus di-resume).
# Override lewat env var: WORKERS, DATA_ROOT, SRC_FOLDS, PROJECT_ROOT, PYTHON.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python3}"
export WORKERS="${WORKERS:-$(nproc)}"
mkdir -p logs/vast_11m
echo "[vast.sh] $(date -Is) python=$($PYTHON --version 2>&1) workers=$WORKERS" | tee -a logs/vast_11m/outer.log
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a logs/vast_11m/outer.log
"$PYTHON" scripts/run_5fold_11m_vast.py --batch 16 --seed 0 --epochs 200 --workers "$WORKERS" "$@" 2>&1 | tee -a logs/vast_11m/outer.log
