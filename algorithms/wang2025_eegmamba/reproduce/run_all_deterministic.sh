#!/usr/bin/env bash
# DETERMINISTIC version of run script (pure-PyTorch Mamba2, strict deterministic PyTorch) to aid reproducibility.
# usage: run_all_deterministic.sh <datasets_dir> <preprocessed> <model_dir> <foundation> <cuda> <num_workers>
set -euo pipefail

PREFIX=upstream/EEGMamba
PREPROC_PREFIX="$PREFIX/preprocessing/preprocessing_for_finetuning/CHB-MIT"
# 5 seeds used:  3407, 0, 1, 2, 3
seed=3407

log() { echo "[$(date '+%F %T')] $*"; }

python "$PREPROC_PREFIX/process1_minmodified.py" -i "$1" -o "$2"
log "Finished process1; starting process2"
python "$PREPROC_PREFIX/process2_minmodified.py" -i "$2"
log "Finished process2; starting finetune"
python "$PREFIX/finetune_main_deterministic.py" \
  --downstream_dataset CHB-MIT \
  --datasets_dir "${2}_seg" \
  --num_of_classes 2 \
  --model_dir "$3/deterministic_seed_${seed}" \
  --foundation_dir "$4" \
  --cuda "$5" \
  --num_workers "$6" \
  --seed "$seed" \
  --results_json "$3/deterministic_seed_${seed}/results.json"
  log "FINISHED finetune with seed=$seed"