# MR-EEGWaveNet: Multiresolutional EEGWaveNet for Seizure Detection from Long EEG Recordings - APSIPA Trans. SIP 2025

*MR-EEGWaveNet: Multiresolutional EEGWaveNet for Seizure Detection from Long EEG Recordings.*
APSIPA Transactions on Signal and Information Processing, vol. 14, no. 1, e32, 2025
(doi:[10.1561/116.20250030](http://dx.doi.org/10.1561/116.20250030); arXiv:[2505.17972](https://arxiv.org/abs/2505.17972)).

The authors released their code and pretrained models (commit `b7de950`, 16 August 2025), which are included
unmodified in `upstream/`. This folder reproduces their Siena experiment in three stages: (i) evaluation of the
released leave-one-subject-out (LOSO) models, (ii) retraining with the published training code, unchanged, and
(iii) retraining with two documented corrections. Each stage differs from the previous one in a single, justified
respect, so that differences in performance can be attributed. An ablation isolates the effect of the input scale.
The retrained models are then evaluated with SzCORE on the datasets they were not trained on.
All modifications are listed in [What we changed](#what-we-changed).

**Status.** Reproduction, ablation and SzCORE evaluation complete.

## What is in this folder

| Item | Description |
|---|---|
| `stages.toml` | The stages, each with a name and the shell command it executes; `python run.py hassan2025_mreegwavenet <name>` runs one |
| `requirements.txt` | Python dependencies, pinned to the versions used for the reported results (Section [Computing environment](#computing-environment)) |
| `config.yaml` | Data paths, patient selection, segment settings, the paper's training settings, and the retraining variants (`original`, `reproduced`, `ablation_volts`) |
| `upstream/` | The authors' code and released models, unmodified |
| `reproduce/` | Our code: `helpers.py` (annotations, preprocessing, segmentation, ECOD, metrics), `evaluate_released.py`, `build_windows.py`, `train_loso.py`, `trainer_reproduce.py` (the authors' trainer with our corrections), `compare.py` (comparison with Table B2 of the paper) and `summarize_variants.py` (mean over patients, per run and over runs, for every variant) |
| `szcore/` | `szcore_predict.py` (SzCORE predictions, one TSV per recording) and `install_epilepsy2bids.sh` (adds `epilepsy2bids` to `.venv` without changing numpy, torch, scipy or mne) |
| `experiments/` | Exploratory analyses: `pretrained_checks.ipynb` (input units, channel order, normalisation, annotation errors) |

Running the stages creates `results/` (our scores: `released/`, `original/`, `reproduced/`, `ablation_volts/`,
`comparison.csv`, `szcore/`) and, excluded from version control, `.venv` (the environment), `logs/`, the trained
`model.pt` files and the cache of training segments (`cache_dir`).

## Weights

| Models | Source | Location |
|---|---|---|
| Authors' released LOSO models (one per patient) | included in the authors' repository | `upstream/` |
| Our retrained models: `original`, `reproduced` (3 runs × 14 folds each), `ablation_volts` (1 run × 14 folds) | [Google Drive folder](https://drive.google.com/drive/folders/<FOLDER_ID>?usp=sharing) (uploaded 2026-12-13) | `results/<variant>/PNXX_runN/model.pt` |

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/<FOLDER_ID>?usp=sharing" -O results
```

## The paper's method, as the code runs it

| Step | Description | Location |
|---|---|---|
| Data | Siena Scalp EEG Database v1.0.0 (PhysioNet): 14 patients with annotated seizures, 512 Hz. The original EDF files are used, not the SzCORE version | `config.yaml: siena_dir` |
| Preprocessing | 19 channels of the 10–20 system in the order given in the paper; resampling from 512 to 500 Hz; FIR band-pass filter 1–60 Hz; notch filter at 50 Hz; input in volts | `reproduce/helpers.py: load_recording` |
| Model | MR-EEGWaveNet-2 (`MP = [10, 2]`): each 10 s segment and its five 2 s sub-segments are processed by depthwise temporal convolutions and channel-mixing convolution blocks; the features are concatenated and classified by a fully connected network | `upstream/architecture.py` |
| Training segments | Seizure segments lie entirely within a seizure, with a stride of 2 s (a seizure shorter than 10 s yields a single centred segment). Non-seizure segments are all non-overlapping 10 s segments without seizure | `reproduce/build_windows.py` |
| Training | Adam optimiser (learning rate 10⁻³, re-initialised at every epoch); batch size 32; class-weighted cross-entropy for a 1:2 seizure:non-seizure ratio, resampled at every epoch; 70/30 training/validation split; at most 300 epochs with early stopping (patience 30) | `upstream/trainer.py`, `upstream/utils.py` |
| Cross-validation | LOSO over the 14 patients, repeated three times (seed 1000 × run index + patient number) | `reproduce/train_loso.py` |
| Evaluation | Each test recording is divided into non-overlapping 10 s segments; a segment is labelled as seizure if more than 50% of its duration overlaps an annotated seizure; decision threshold 0.5 | `reproduce/helpers.py: segment, run_patient` |
| Post-processing | ECOD, an unsupervised outlier detector, is fitted on each recording; a positive segment is retained only if its anomaly score is at least the mean score of the recording | `reproduce/helpers.py: ecod_mask`, `upstream/ECOD-example/` |
| Metrics | Segment-level precision, recall, specificity and F1, the AUC of the segment probabilities, and the detection rate (Det), the fraction of seizures with at least one correctly detected overlapping segment. Computed per patient, then averaged across patients | `reproduce/helpers.py: metrics` |

The following elements are specified neither by the paper nor by the released code and were defined by us: the
segment labelling rule (more than 50% overlap), the evaluation code (none was released) and the random seeds.

## What we changed

| Change | Location | Justification |
|---|---|---|
| Annotation corrections: the seizure end time of PN00-3 (19.29.29) is read as 18.29.29; recording names in the annotation files are matched to the EDF files (e.g. `PN01.edf` vs `PN01-1.edf`); recordings spanning midnight are handled | `reproduce/helpers.py: parse_seizure_list, match_annotations` | The annotated end of the PN00-3 seizure is later than the end of the recording (18.57.13), implying a 61-minute seizure; we interpret it as an hour typo (60 s seizure). Unmatched names would leave seizures unlabelled |
| ECOD scores computed in chunks, without z-scoring | `reproduce/helpers.py: ecod_mask` | Memory use. ECOD depends only on the ranks of the features, which z-scoring does not alter; both implementations were verified to produce identical outputs |
| `tot_feat_len = 192` passed to `Model` | `reproduce/helpers.py: build_model` | Required by the model class but absent from the usage example in the authors' documentation |
| **`reproduced` only:** input expressed in microvolts rather than volts | `config.yaml: variants` | The paper does not state the input units. The released models expect volts (on PN00-1, an F1 of 0.40 in volts; no positive prediction in microvolts). When retraining with inputs in volts (amplitudes of order 10⁻⁵), the running statistics of the batch normalisation layers did not match the training batches: for the same training batch, the loss in evaluation mode was several times the loss in training mode (PN17 in the ablation: ≈700 vs ≈30,000). Expressing the input in microvolts removed this discrepancy. The ablation `ablation_volts` quantifies the effect (see results) |
| **`reproduced` only:** early stopping retains the epoch with the lowest validation loss from the first epoch onwards | `reproduce/trainer_reproduce.py` | The paper (Section 5) describes keeping the best epoch. In the released trainer, the reference to the best model is updated only after the first `patience` epochs (30), whereas the comparison is made against the lowest validation loss over all epochs. If this minimum occurs within the first 30 epochs, the initial model is returned |
| **`reproduced` only:** execution on CUDA, Apple MPS or CPU; reporting of the evaluation-mode loss of a training batch | `reproduce/trainer_reproduce.py` | Training on Apple hardware, and the diagnostic underlying the change of input units. Neither modifies the optimisation |

The `original` variant uses `upstream/trainer.py` and inputs in volts, without modification. The `ablation_volts`
variant uses `trainer_reproduce.py` (paper's early stopping) with inputs in volts, for one run.

## Results on Siena

LOSO, after ECOD post-processing, mean over the 14 patients; ± is the standard deviation over runs.
Per-patient results are given in `results/comparison.csv` and `results/comparison_f1.png`;
`reproduce/summarize_variants.py` prints this table (with and without ECOD) from the per-fold `results.json`.

| | Input | Early stopping | Pre (%) | Rec (%) | Spe (%) | F1 | AUC | Det |
|---|---|---|---|---|---|---|---|---|
| Paper, Table B2 (3 runs) | – | – | 28.7 | 79.7 | 95.1 | 0.336 | 0.942 | 0.94 |
| Released models (1 model per patient) | V | – | 16.0 | 62.9 | 91.5 | 0.191 | 0.892 | 0.94 |
| `original` (3 runs) | V | released trainer | 1.3 | 56.4 | 77.2 | 0.024 ± 0.003 | 0.486 ± 0.021 | 0.58 |
| `ablation_volts` (1 run) | V | paper | 1.2 | 60.0 | 75.3 | 0.022 | 0.524 | 0.64 |
| `reproduced` (3 runs) | µV | paper | 32.0 | 55.0 | 98.0 | 0.341 ± 0.030 | 0.848 ± 0.011 | 0.83 |

Statistical comparisons use the per-patient F1 (Wilcoxon signed-rank test; Spearman rank correlation with the paper).

- **Released models.** The released models perform below the reported values on 10 of 14 patients (p = 0.013),
  while largely preserving the ranking of patients (ρ = 0.74). Since the retrained models are evaluated with the same
  pipeline and reproduce the reported mean, the discrepancy is more plausibly explained by a difference between the
  released weights and the models underlying Table B2, or by an unreported preprocessing step, than by our
  evaluation.
- **Published training code.** Retraining with the unmodified code yields chance-level models on every patient
  (mean AUC 0.486, range 0.41–0.55), with precision close to zero.
- **Ablation.** With the paper's early stopping but inputs in volts, the models remain at chance level (F1 0.022,
  AUC 0.524). The input scale therefore accounts for the difference between `original` and `reproduced`; the
  early-stopping correction alone does not recover performance.
- **Corrected retraining.** With microvolt inputs and the paper's early stopping, the mean F1 (0.341; runs 0.325,
  0.376, 0.323) agrees with the reported value: we find no significant difference from the paper (7 patients above,
  7 below; p = 0.54; ρ = 0.75). The corrected models outperform the released models on 12 of 14 patients
  (p = 0.001). The error profile differs from the paper's, with higher precision and specificity and lower recall,
  AUC and detection rate. ECOD changes the mean F1 little (0.336 without, 0.341 with).
- **Non-seizure segments.** An earlier run on Apple hardware, which used a random pool of 10 times the number of
  seizure segments instead of all non-seizure segments, gave a comparable mean F1 (0.351; no significant difference,
  p = 0.86). Patient PN11, whose recordings contain a large electrode artifact on O1, failed in that run (F1 = 0) and
  is detected when all non-seizure segments are used (F1 = 0.12, AUC = 0.67). Interpolating O1 had also restored
  detection in the earlier run (AUC 0.43 → 0.79); as this intervention was identified after inspecting the test
  results, it is not part of any reported figure.
- **Limitations.** The sample comprises 14 patients, so the reported p-values are indicative; the per-patient F1 in
  the paper ranges from 0.04 to 0.92, so the mean depends strongly on a few patients. The released models consist of
  one model per patient, whereas the paper reports the mean of three runs. The ablation uses one run.

## Testing with SzCORE

**Models.** The 14 LOSO models of `reproduced`, run 0. On every dataset other than Siena, no single fold model can
be selected on a common validation set (each fold has its own validation patients), so the 14 models are combined
by majority vote: a segment is positive if more than half of the models predict p > 0.5, as in ESL's SzCORE entry
for EEGWaveNet. On Siena, each subject is predicted by the fold model that did not see it (LOSO), so Siena remains a
held-out evaluation.

**Prediction** (`szcore/szcore_predict.py`):
1. **Channels:** the 19 channels of the SzCORE BIDS montage (common-average reference, 256 Hz), in the paper's order.
2. **Preprocessing (same as training):** resampling to 500 Hz, FIR band-pass 1–60 Hz, 50 Hz notch, input in µV,
   non-overlapping 10 s segments.
3. **Decision:** majority vote of the 14 models (or the LOSO model on Siena), then ECOD per recording, as in the
   paper. Touching seizure segments are merged into one event, since SzCORE scores events.
4. **No other post-processing.** Segment probabilities are saved in `results/szcore/reproduced_run0/<dataset>_probs/`.

CHB-MIT cannot be evaluated: its SzCORE version is bipolar, without the 19 referential electrodes the model needs
(as noted in the SzCORE challenge paper for referential models).

The models were trained on the original Siena reference, whereas SzCORE provides common-average channels; this
difference is part of what the SzCORE evaluation measures.

**Results** (event-based, mean ± standard deviation over subjects; false positives per 24 h). Sample-based scores
are in `results/szcore/reproduced_run0/<dataset>.json`.

| Dataset | F1 | Sensitivity | Precision | FP / 24 h |
|---|---|---|---|---|
| Siena † | pending | | | |
| SeizeIT | 0.067 ± 0.084 | 0.829 ± 0.262 | 0.038 ± 0.052 | 68.7 ± 83.4 |
| Dianalund | 0.087 ± 0.124 | 0.812 ± 0.318 | 0.053 ± 0.096 | 60.6 ± 61.5 |
| TUH | 0.289 ± 0.362 | 0.717 ± 0.378 | 0.279 ± 0.362 | 90.1 ± 116.0 |
| CHB-MIT | incompatible montage | | | |

† LOSO: each subject is scored by the model that did not see it during training.

The model detects most seizures (72–81%) at the cost of many false alarms (60–90 per day). It performs best on TUH,
whose many short seizures favour a sensitive detector, and its precision is lowest on Dianalund.

## Computing environment

All reported results were obtained on the EPFL RCP cluster (Linux, x86-64; NVIDIA V100 for training) with
Python 3.11, PyTorch 2.7.1 (CUDA 12.6), MNE 1.8.0, NumPy 1.24.4 and SciPy 1.11.4. PyTorch, MNE and NumPy match the
versions reported by the authors; Python 3.9 and scikit-learn 1.0.2 could not be used in this image, which does not
affect the computation (scikit-learn computes the AUC only). On Apple silicon, individual segment predictions differ
slightly because of floating-point differences (PN00 with the released model: F1 0.479 vs 0.464 on RCP); all
compared results therefore come from the same environment.

SzCORE predictions ran on CPU (one TUH shard on GPU, which can only change the last floating-point digits of the
probabilities). Scoring uses the repository's shared environment `shared/.venv-scoring`, which on RCP was built in a
`python:3.13` container and must be run with that image.

## How to run

From the repository root (`python run.py hassan2025_mreegwavenet` lists every stage). Set `siena_dir` in
`config.yaml` to the Siena Scalp EEG Database ([PhysioNet](https://physionet.org/content/siena-scalp-eeg/1.0.0/));
`patients` selects a subset of patients.

```bash
python run.py hassan2025_mreegwavenet setup               # environment (.venv)
python run.py hassan2025_mreegwavenet evaluate-released   # the authors' released models (results/released)
python run.py hassan2025_mreegwavenet build-windows       # training segments of all patients, extracted once
python run.py hassan2025_mreegwavenet train-original      # retraining with the authors' code (requires a CUDA GPU)
python run.py hassan2025_mreegwavenet train-reproduced    # retraining with our corrections
python run.py hassan2025_mreegwavenet train-ablation      # inputs in volts with the paper's early stopping (1 run)
python run.py hassan2025_mreegwavenet compare             # comparison with Table B2 of the paper
python run.py hassan2025_mreegwavenet summarize           # results table of every variant

python run.py hassan2025_mreegwavenet szcore-predict --dataset tuh     # SzCORE predictions (BIDS in data/bids/)
python run.py hassan2025_mreegwavenet szcore-score --dataset tuh       # SzCORE scores (shared scoring environment)
```

Folds with an existing `results.json`, and recordings with an existing TSV, are skipped, so an interrupted run can be
resumed. The authors' trainer uses eight data-loader workers, which require a large shared-memory segment in
containers (`--large-shm` on RCP). A large dataset can be split over `n` jobs with the environment variable
`SHARD=k/n` (`k = 0 … n−1`); the outputs are identical. With few CPU cores per job, set `OMP_NUM_THREADS=1`.