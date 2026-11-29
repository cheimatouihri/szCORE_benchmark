#!/usr/bin/env bash
# usage: run_all.sh <datasets_dir> <preprocessed> <model_dir> <foundation> <cuda> <num_workers>
set -euo pipefail

PREFIX=upstream/EEGMamba
PREPROC_PREFIX="$PREFIX/preprocessing/preprocessing_for_finetuning/CHB-MIT"

python "$PREPROC_PREFIX/process1_modified_bids.py" -i "$1" -o "$2"
python "$PREPROC_PREFIX/process2_modified.py" -i "$2"
python "$PREFIX/finetune_main.py" \
  --downstream_dataset CHB-MIT \
  --datasets_dir "${2}_seg" \
  --num_of_classes 2 \
  --model_dir "$3" \
  --foundation_dir "$4" \
  --cuda "$5" \
  --num_workers "$6" \
  --epochs 2
