#!/bin/bash
# Runs the model analysis for every algorithm of the repository, then executes analysis/model_analysis.ipynb.
# For each scored SzCORE result (algorithms/<alg>/results/szcore/<tag>/<dataset>/ next to <dataset>.json) it runs
# analysis/analyze_predictions.py; the model is named <alg>, or <alg>__<tag> when an algorithm has several tags.
# Run from the repository root, in a python:3.13 container (the image shared/.venv-scoring was built in):
#     bash analysis/run_model_analysis.sh
# Optional: only some algorithms, e.g.  ALGOS=zhou2025_csbrain,hassan2025_mreegwavenet bash analysis/run_model_analysis.sh
set -euo pipefail
PY=shared/.venv-scoring/bin/python

for json in algorithms/*/results/szcore/*/*.json; do
    dir=${json%.json}                               
    [ -d "$dir" ] || continue                       
    ds=$(basename "$dir")
    tag=$(basename "$(dirname "$dir")")
    alg=$(echo "$dir" | cut -d/ -f2)
    if [ -n "${ALGOS:-}" ] && [[ ",$ALGOS," != *",$alg,"* ]]; then continue; fi
    n_tags=$(ls -d algorithms/"$alg"/results/szcore/*/ | wc -l)
    model=$alg
    [ "$n_tags" -gt 1 ] && model="${alg}__${tag}"
    echo "== $model / $ds"
    $PY analysis/analyze_predictions.py "$model" "$dir" "$ds"
done

pip install --quiet --user pandas matplotlib scipy scikit-posthocs nbconvert ipykernel
cd analysis
python -m nbconvert --to notebook --execute --inplace model_analysis.ipynb
echo "done: analysis/model_analysis.ipynb and analysis/figures/"