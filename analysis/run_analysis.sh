#!/bin/bash
# Dianalund analysis, end to end. Run from the repository root, in a python:3.12 container (the image in which
# shared/.venv-scoring was built):  bash analysis/run_analysis.sh
#   1. links the predictions used in the report            (collect_predictions.sh)
#   2. scores each model and run per subject with SzCORE   (analyze_predictions.py -> results/<model>/<run>/)
#   3. runs the statistical comparison                     (dianalund_stats.py -> results/dianalund_stats.txt)
set -euo pipefail
bash analysis/collect_predictions.sh

for dir in analysis/predictions/*/*/dianalund; do
    run=$(basename "$(dirname "$dir")")
    model=$(basename "$(dirname "$(dirname "$dir")")")
    echo "== $model / $run"
    shared/.venv-scoring/bin/python analysis/analyze_predictions.py "$model/$run" "$dir" dianalund
done

pip install --quiet --user pandas scipy
python analysis/dianalund_stats.py analysis/results | tee analysis/results/dianalund_stats.txt