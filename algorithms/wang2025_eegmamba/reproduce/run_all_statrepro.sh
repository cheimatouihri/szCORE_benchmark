#!/usr/bin/env bash
# Copy of run_all.sh for the STATISTICAL REPRODUCIBILITY version (authors' mamba_ssm kernels, several seeds).
# usage: run_all_statrepro.sh <datasets_dir> <preprocessed> <model_dir> <foundation> <cuda> <num_workers>
set -euo pipefail

PREFIX=upstream/EEGMamba
PREPROC_PREFIX="$PREFIX/preprocessing/preprocessing_for_finetuning/CHB-MIT"
seeds=(3407 0 1 2 3)

log() { echo "[$(date '+%F %T')] $*"; }

python "$PREPROC_PREFIX/process1_modified_bids.py" -i "$1" -o "$2"
log "Finished process1; starting process2"
python "$PREPROC_PREFIX/process2_modified.py" -i "$2"
log "Finished process2; starting finetune"

RESULTS=()
for seed in "${seeds[@]}"; do
  OUT="$3/statrepro_seed_${seed}"
  python "$PREFIX/finetune_main_statrepro.py" \
    --downstream_dataset CHB-MIT \
    --datasets_dir "${2}_seg" \
    --num_of_classes 2 \
    --model_dir "$OUT" \
    --foundation_dir "$4" \
    --cuda "$5" \
    --num_workers "$6" \
    --seed "$seed" \
    --results_json "$OUT/results.json"
  RESULTS+=("$OUT/results.json")
  log "FINISHED finetune with seed=$seed"
done