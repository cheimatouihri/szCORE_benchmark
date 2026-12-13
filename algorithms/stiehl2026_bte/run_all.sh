#!/bin/bash
# Full reproduction: preprocessing, the six configurations of Tables I/II/IV, two extra CNN-Merged seeds (Table III), report.
# usage: bash run_all.sh <tusz_v2.0.3_root> [extra train.py args, e.g. --epochs 300 --patience 100]
set -e
TUSZ=$1; shift
python preprocess.py "$TUSZ" preprocessed
python train.py --data preprocessed --model merged "$@"
python train.py --data preprocessed --model lstm --montage avg "$@"
python train.py --data preprocessed --model lstm --montage bip "$@"
python train.py --data preprocessed --model gru --montage avg "$@"
python train.py --data preprocessed --model gru --montage bip "$@"
python train.py --data preprocessed --model ft "$@"
python train.py --data preprocessed --model merged --seed 1 "$@"
python train.py --data preprocessed --model merged --seed 2 "$@"
python report.py runs
