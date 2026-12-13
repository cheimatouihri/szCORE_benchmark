#!/bin/bash
# Reproduce CSBrain (Zhou et al., NeurIPS 2025) on CHB-MIT with the authors' pipeline.
# CSBrain has no CHB-MIT preprocessing of its own: it reuses CBraMod's (github.com/wjq-learning/CBraMod @ b9e9610,
# preprocessing/CHB-MIT/process1.py + process2.py). reproduce/chbmit_process{1,2}.py are those two files with only
# their hard-coded paths replaced (lines marked "# [reproduce]").
#   usage: bash reproduce/run_chbmit.sh            (run from algorithms/zhou2025_csbrain/)
#   env:   CHB_RAW = raw PhysioNet CHB-MIT 1.0.0 folder (contains chb01/, chb02/, ...)
#          CHB_OUT = where processed recordings, 10 s windows and the input cache go (outside git, ~310 GB)
#          SEEDS   = seeds to fine-tune (default: 0; the paper averages 5)
# Every stage skips work that is already done, so the script can be restarted safely.
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)          # algorithms/zhou2025_csbrain
UP="$HERE/upstream"                              # CSBrain @ 185aee5, unmodified
WEIGHTS="$HERE/models/pth/CSBrain.pth"
RES="$HERE/results"
: "${CHB_RAW:?set CHB_RAW}"
: "${CHB_OUT:?set CHB_OUT}"
SEEDS=${SEEDS-"0"}   # SEEDS="" (set but empty) = preprocessing only
export CHB_RAW CHB_OUT

[ -f "$WEIGHTS" ] || { echo "missing $WEIGHTS"; exit 1; }
mkdir -p "$RES/logs" "$CHB_OUT"

# ---- 1. process1: keep the bipolar channels of each EDF + seizure times -> one .pkl per recording ------------
#         (CBraMod's list skips chb12, chb13 and chb17, all training patients)
if [ ! -f "$CHB_OUT/.process1_done" ]; then
  python "$HERE/reproduce/chbmit_process1.py" 2>&1 | tee "$RES/logs/chbmit_process1.log"
  touch "$CHB_OUT/.process1_done"
fi

# ---- 2. process2: 16 channels, 10 s windows at 256 Hz, labels, split by patient ---------------------------------
#         code split: train chb01-20, val chb21-22, test chb23-24 (the paper says 1-19 / 20-21 / 22-23)
if [ ! -f "$CHB_OUT/.process2_done" ]; then
  python "$HERE/reproduce/chbmit_process2.py" 2>&1 | tee "$RES/logs/chbmit_process2.log"
  touch "$CHB_OUT/.process2_done"
fi
for s in train val test; do echo "$s: $(ls "$CHB_OUT/processed_seg/$s" | wc -l) windows"; done

# ---- 2b. one-time cache of the loader's output (reproduce/cache_chbmit.py): bit-identical inputs, much faster epochs
python "$HERE/reproduce/cache_chbmit.py" 2>&1 | tee -a "$RES/logs/chbmit_cache.log"
export CHB_CACHE="$CHB_OUT/cache"

# ---- 3. fine-tune with the authors' settings (their sh/finetune_CSBrain_CHB-MIT.sh); reproduce/finetune.py = upstream finetune_main.py + parallel data loading
for s in $SEEDS; do
  out="$RES/chbmit/seed$s"
  if ls "$out"/*.pth >/dev/null 2>&1; then echo "skip chbmit seed $s"; continue; fi
  python "$HERE/reproduce/finetune.py" \
      --downstream_dataset CHB-MIT --num_of_classes 2 \
      --datasets_dir "$CHB_OUT/processed_seg" \
      --foundation_dir "$WEIGHTS" --use_pretrained_weights --model CSBrain \
      --model_dir "$out" --seed "$s" \
      --lr 0.0001 --weight_decay 0.05 --dropout 0.1 \
      2>&1 | tee "$RES/logs/chbmit_seed$s.log"
done

echo "done. test metrics are at the end of results/logs/chbmit_seed*.log; paper Table 10: BAcc 0.7262, AUC-PR 0.5164, AUROC 0.8915"