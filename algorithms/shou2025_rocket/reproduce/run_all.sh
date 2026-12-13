#!/bin/bash
# Run the commands to reproduce the paper. Trains every model of the paper (5 folds each) on TUSZ, scores every
# fold on TUSZ (its own test subjects) and on Siena, then builds the tables. Run from algorithms/shou2025_rocket/.
# usage: bash reproduce/run_all.sh [siena_root] [config]
set -e
SIENA=${1:-../../data/siena}; CFG=${2:-config.yaml}
RES=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['result_dir'])" "$CFG")
for m in detach_rocket detach_ensemble catch22 EEGNet; do python upstream/pipeline.py "$CFG" $m; done
python upstream/FFT.py "$CFG"
for f in models/*_split_[1-5].pkl; do
  id=$(basename "$f" .pkl)
  case $id in fft_*) ev=upstream/evaluate_FFT.py ;; *) ev=upstream/evaluate.py ;; esac
  python $ev "$id" --dataset TUSZ
  python $ev "$id" --dataset Siena --root "$SIENA"
done
python reproduce/aggregate.py "$RES"
