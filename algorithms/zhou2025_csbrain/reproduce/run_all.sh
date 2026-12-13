#!/bin/bash
# Reproduce CSBrain (Zhou et al., NeurIPS 2025) on Siena with the authors' own pipeline.
#   usage: bash reproduce/run_all.sh            (run from algorithms/zhou2025_csbrain/)
#   env:   SIENA_RAW  = raw PhysioNet Siena folder (contains PN00/, PN01/, ...)
#          SIENA_OUT  = where preprocessed windows + split JSONs go (outside git)
#          SEEDS      = seeds to fine-tune (default: 5 seeds, as in the paper)
# Every stage skips work that is already done, so the script can be restarted safely.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)          # algorithms/zhou2025_csbrain
UP="$HERE/upstream"                              # authors' code @ 185aee5, unmodified
WEIGHTS="$HERE/models/pth/CSBrain.pth"           # pretrained backbone from the authors' Drive
RES="$HERE/results"
: "${SIENA_RAW:?set SIENA_RAW}"
: "${SIENA_OUT:?set SIENA_OUT}"
SEEDS=${SEEDS-"0 1 2 3 4"}   # SEEDS="" (set but empty) = preprocessing only
export SIENA_RAW SIENA_OUT

[ -f "$WEIGHTS" ] || { echo "missing $WEIGHTS (download pth/ from the authors' Drive into models/)"; exit 1; }
mkdir -p "$RES/logs" "$SIENA_OUT/cross_subject_json"

# ---- 1. Preprocess: one EDF folder per patient -> 10 s windows (.pkl) -------------
for pt in PN00 PN01 PN03 PN05 PN06 PN07 PN09 PN10 PN11 PN12 PN13 PN14 PN16 PN17; do
  if [ -d "$SIENA_OUT/processed_segments/$pt" ] && [ -n "$(ls -A "$SIENA_OUT/processed_segments/$pt")" ]; then
    echo "skip preprocessing $pt"; continue
  fi
  python "$HERE/reproduce/siena_data_process.py" -p "$pt" 2>&1 | tee "$RES/logs/prep_$pt.log"
  n=$(ls "$SIENA_OUT/processed_segments/$pt" 2>/dev/null | wc -l)
  echo "$pt: $n windows"; [ "$n" -gt 0 ] || echo "WARNING: no windows for $pt (check file names)"
done

# ---- 2. Split JSONs (authors' split: PN<=12 train/val 8:2 per subject, PN>12 test) ---
if [ ! -f "$SIENA_OUT/cross_subject_json/test.json" ]; then
  python "$HERE/reproduce/siena_json_generate.py" 2>&1 | tee "$RES/logs/json.log"
fi

# ---- 3. Fine-tune with the authors' settings (their sh/finetune_CSBrain_siena.sh) ----
for s in $SEEDS; do
  out="$RES/siena/seed$s"
  if ls "$out"/*.pth >/dev/null 2>&1; then echo "skip siena seed $s"; continue; fi
  python "$HERE/reproduce/finetune.py" \
      --downstream_dataset siena --num_of_classes 2 \
      --datasets_dir "$SIENA_OUT/cross_subject_json" \
      --foundation_dir "$WEIGHTS" --use_pretrained_weights --model CSBrain \
      --model_dir "$out" --seed "$s" \
      --lr 0.0001 --weight_decay 0.05 --dropout 0.1 \
      2>&1 | tee "$RES/logs/siena_seed$s.log"
done

echo "done. test metrics are printed at the end of each results/logs/siena_seed*.log"