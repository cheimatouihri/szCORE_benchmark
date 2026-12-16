#!/bin/bash
# Gathers the Dianalund predictions used in the report under one layout, as links (nothing copied, the algorithms'
# folders are untouched):  analysis/predictions/<model>/<run>/dianalund  ->  algorithms/<algorithm>/.../dianalund
set -euo pipefail
A=algorithms
DEST=analysis/predictions
rm -rf "$DEST"

link() {   # link <model> <run> <source folder>
    if [ ! -d "$3" ]; then echo "missing: $3" >&2; return; fi
    mkdir -p "$DEST/$1/$2"
    ln -s "$(realpath --relative-to="$DEST/$1/$2" "$3")" "$DEST/$1/$2/dianalund"
    printf '%-20s %-8s %5d recordings  <- %s\n' "$1" "$2" \
        "$(find -L "$DEST/$1/$2/dianalund" -name '*_events.tsv' | wc -l)" "$3"
}

link baseline      run0 "$A/cnn_baseline/results/szcore/dianalund"
link csbrain       run0 "$A/zhou2025_csbrain/results/szcore/seed0/dianalund"
link eegmamba      run0 "$A/wang2025_eegmamba/szcore/predictions/dianalund/thr_0.5"
link evobrain      run0 "$A/kotoge2025_evobrain/szcore/predictions/dianalund"
link mr_eegwavenet run0 "$A/hassan2025_mreegwavenet/results/szcore/reproduced_run0/dianalund"

R=$A/shou2025_rocket/results/szcore
for k in 1 2 3 4 5; do
    link d_rocket          "fold$k" "$R/detach_rocket_1203_115830_split_$k/dianalund"
    link d_rocket_ensemble "fold$k" "$R/detach_ensemble_1208_092456_split_$k/dianalund"
    link stft_svm          "fold$k" "$R/fft_1208_092456_split_$k/dianalund"
    link eegnet            "fold$k" "$R/EEGNet_1208_092456_split_$k/dianalund"
done

for s in 0 1 2; do
    link cnn_rnn "seed$s" "$A/stiehl2026_bte/results/szcore/merged_multi_s$s/bids/dianalund"
done
echo "done: $DEST"