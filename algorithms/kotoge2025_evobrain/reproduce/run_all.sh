#!/usr/bin/env bash
# usage: run_all.sh <data_dir> <resampled_dir> <preprocessed_dir> <out_dir>
set -euo pipefail

CLIP_LEN=12

cd upstream/EvoBrain

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python data/resample_signals_modified.py --raw_edf_dir "$1" \
  --save_dir "$2"
python data/create_annotated_file_markers.py --resampled_dir "$2" \
  --bids_dir "$1" --clip_len $CLIP_LEN
python data/preprocess_detection_modified.py --resampled_dir "$2" \
  --raw_data_dir "$1" --output_dir "$3" \
  --clip_len $CLIP_LEN --is_fft
python main_modified.py --dataset CHBMIT \
  --input_dir "$2" --raw_data_dir "$1" --save_dir "$4" \
  --model_name evobrain --num_epochs 100 --use_fft
