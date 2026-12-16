# Model comparison on Dianalund

Tests whether the differences between the models on Dianalund are statistically significant, following the statistical protocol of the SzCORE challenge paper (Dan et al., ICML 2026). 

Dianalund is used
because no model was trained on it and every model is scored on the same 65 subjects. Nothing is tuned here: the
predictions are exactly the ones scored for the report.

## What is in this folder

| File | Description |
|---|---|
| `collect_predictions.sh` | Gathers the Dianalund predictions used in the report as links : `predictions/<model>/<run>/dianalund` |
| `analyze_predictions.py` | Scores one prediction set per subject with SzCORE's own code (`szcore_evaluation` / `timescoring`, same loop as the official scorer) and writes `results/<model>/<run>/dianalund_subjects.csv` |
| `dianalund_stats.py` | The statistics: mean F1 and mean rank per model, Friedman test, Wilcoxon signed-rank tests against the best-ranked model with Holm correction, Cliff's delta |
| `run_analysis.sh` | Runs the three steps above; the statistics are printed and saved to `results/dianalund_stats.txt` |

`predictions/` and `results/` are generated and not part of the repository.

## Which predictions

| Model | Runs | Source (under `algorithms/`) |
|---|---|---|
| Baseline | 1 | `cnn_baseline/results/szcore/dianalund` |
| CSBrain | 1 | `zhou2025_csbrain/results/szcore/seed0/` (seed with the best validation balanced accuracy) |
| EEGMamba | 1 | `wang2025_eegmamba/szcore/predictions/dianalund/thr_0.5` (the code's decision threshold) |
| EvoBrain | 1 | `kotoge2025_evobrain/szcore/predictions/dianalund` (12 s model) |
| D-ROCKET, D-ROCKET Ens., STFT + SVM, EEGNet | 5 folds | `shou2025_rocket/results/szcore/<model>_..._split_<1-5>/` |
| MR-EEGWaveNet | 1 | `hassan2025_mreegwavenet/results/szcore/reproduced_run0/` (majority vote of the 14 LOSO models) |
| CNN-RNN | 3 seeds | `stiehl2026_bte/results/szcore/merged_multi_s<0-2>/bids/` |


## The tests

1. **Friedman test** on per-subject event F1: do the models differ at all? It compares ranks within each subject, so
   it does not assume normality (F1 has many zeros).
2. **Wilcoxon signed-rank tests**, best-ranked model against each other model, with **Holm correction** for the
   number of comparisons: is the best model significantly better?
3. **Cliff's delta**: how large is each difference? (|δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, otherwise
   large.)

## Checks

- **Same numbers as SzCORE.** The mean over subjects of the per-subject scores equals the official score;
  `analyze_predictions.py` prints `(OK)` when it finds the official score file next to the predictions. The mean F1
  of every model printed by `dianalund_stats.py` matches the report's results table.
- **Complete prediction sets.** `collect_predictions.sh` prints the number of recordings of each set: 3,345 expected
  (the 2,917 with annotations are scored).

## How to run

From the repository root, in a `python:3.13` container (the image in which `shared/.venv-scoring` was built):

```bash
bash analysis/run_analysis.sh
```

On RCP:

```bash
runai submit --name dianalund-stats --image python:3.13 --cpu 2 --memory 8G --backoff-limit 0 \
  --run-as-uid $UID_ --run-as-gid $GID_ \
  --existing-pvc claimname=course-cs-433-shared-ro,path=/ro --existing-pvc claimname=course-cs-433-scratch-g04,path=/scratch \
  --working-dir /scratch/szCORE_benchmark --environment HOME=/tmp \
  --command -- bash analysis/run_analysis.sh
```

If the per-subject results already exist, only the statistics need to run (seconds, needs `pandas` and `scipy`):
`python analysis/dianalund_stats.py analysis/results`. 

Full run: about 15–30 min on CPU.