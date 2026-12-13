#!/usr/bin/env bash
# usage: run_all.sh <data_dir> <resampled_dir> <preprocessed_dir> <out_dir>
set -euo pipefail

CLIP_LEN=12  # length of a segment/clip, in seconds
TIME_STEP_SIZE=1  # time step size, in seconds
# 5 seeds used:  123, 0, 1, 2, 3
seed=123

log() { echo "[$(date '+%F %T')] $*"; }

cd upstream/EvoBrain

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python data/resample_signals.py --raw_edf_dir "$1" \
  --save_dir "$2"
log "Finished resampling; starting create file markers"
python data/create_annotated_file_markers.py --resampled_dir "$2" \
  --bids_dir "$1" --clip_len $CLIP_LEN
log "Finished create file markers; starting preprocessing"
python data/preprocess_detection_modified.py --resampled_dir "$2" \
  --raw_data_dir "$1" --output_dir "$3" \
  --clip_len $CLIP_LEN --is_fft
log "Finished preprocessing; starting training"
# Note: LR value is from paper and differs from default.
python main_modified.py --input_dir "$2" --raw_data_dir "$1" --save_dir "$4" \
  --preproc_dir "$3/clipLen${CLIP_LEN}_timeStepSize${TIME_STEP_SIZE}" \
  --model_name evobrain --num_epochs 100 --use_fft \
  --time_step_size "$TIME_STEP_SIZE" \
  --lr_init "1e-4" \
  --max_seq_len "$CLIP_LEN" \
  --rand_seed "$seed"