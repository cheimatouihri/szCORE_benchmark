#!/usr/bin/env bash
# Copy of run_all.sh for the STATISTICAL REPRODUCIBILITY version (authors' mamba_ssm kernels, several seeds).
# usage: run_all_statrepro.sh <datasets_dir> <preprocessed> <model_dir> <foundation> <cuda> <num_workers> [seeds]
#   seeds: space-separated list, default "3407 1 2 3 4" (3407 is the authors' default seed)
# Set SKIP_PREPROCESS=1 to reuse an existing <preprocessed>_seg directory (preprocessing is deterministic).
set -euo pipefail

PY=${PYTHON:-python}
PREFIX=upstream/EEGMamba
PREPROC_PREFIX="$PREFIX/preprocessing/preprocessing_for_finetuning/CHB-MIT"
SEEDS=${7:-"3407 1 2 3 4"}

if [[ "${SKIP_PREPROCESS:-0}" != "1" ]]; then
  $PY "$PREPROC_PREFIX/process1_modified_bids.py" -i "$1" -o "$2"
  $PY "$PREPROC_PREFIX/process2_modified.py" -i "$2"
fi

RESULTS=()
for SEED in $SEEDS; do
  OUT="$3/statrepro_seed_${SEED}"
  $PY "$PREFIX/finetune_main_statrepro.py" \
    --downstream_dataset CHB-MIT \
    --datasets_dir "${2}_seg" \
    --num_of_classes 2 \
    --model_dir "$OUT" \
    --foundation_dir "$4" \
    --cuda "$5" \
    --num_workers "$6" \
    --seed "$SEED" \
    --results_json "$OUT/results.json"
  RESULTS+=("$OUT/results.json")
done

$PY reproduce/aggregate_seeds_statrepro.py --out "$3/statrepro_summary.json" "${RESULTS[@]}"
