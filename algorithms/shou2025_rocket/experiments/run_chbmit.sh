#!/bin/bash
# NOT FROM THE AUTHORS: our extra experiment, not in the paper. CHB-MIT only has 18 bipolar channels, so this converts
# TUSZ to the same channels, trains every model on it (5 folds each, as reproduce/run_all.sh) and scores every fold on
# all of CHB-MIT. Work files go in experiments/chbmit_run/ (not in git), the tables in results/experiments/chbmit.md.
# Run from algorithms/shou2025_rocket/.   usage: bash experiments/run_chbmit.sh [tusz_root] [chbmit_root] [config]
set -e
TUSZ=$(cd "${1:-../../data/tusz}" && pwd); CHB=$(cd "${2:-../../data/chbmit}" && pwd); CFG=${3:-config.yaml}
W=experiments/chbmit_run; mkdir -p $W results/experiments
python experiments/tusz_to_bipolar.py "$TUSZ" $W/tusz_bipolar
sed "s|^bids_root:.*|bids_root: '$PWD/$W/tusz_bipolar'|" "$CFG" > $W/config.yaml
cd $W  # its models/, results/ and preprocessed/ stay apart from the reproduction's
for m in detach_rocket detach_ensemble catch22 EEGNet; do python ../../upstream/pipeline.py config.yaml $m; done
python ../../upstream/FFT.py config.yaml
for f in models/*_split_[1-5].pkl; do
  id=$(basename "$f" .pkl)
  case $id in fft_*) ev=../../upstream/evaluate_FFT.py ;; *) ev=../../upstream/evaluate.py ;; esac
  python $ev "$id" --dataset CHBMIT --root "$CHB"
done
RES=$(python -c "import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))['result_dir'])" config.yaml)
python ../../reproduce/aggregate.py "$RES"
cp "$RES/summary.md" ../../results/experiments/chbmit.md
