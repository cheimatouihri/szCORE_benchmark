# MR-EEGWaveNet: Multiresolutional EEGWaveNet for Seizure Detection from Long EEG Recordings - APSIPA Trans. SIP 2025

*MR-EEGWaveNet: Multiresolutional EEGWaveNet for Seizure Detection from Long EEG Recordings.*
APSIPA Transactions on Signal and Information Processing, vol. 14, no. 1, e32, 2025
(doi:[10.1561/116.20250030](http://dx.doi.org/10.1561/116.20250030); arXiv:[2505.17972](https://arxiv.org/abs/2505.17972)).

The authors released the code and pretrained models (commit `b7de950`, 16 August 2025), which are included
unmodified in `upstream/`.

This folder reproduces the paper's Siena experiment in three stages: (i) evaluation of the released
leave-one-subject-out (LOSO) models, (ii) retraining with the published training code, unchanged, and (iii)
retraining with two documented adaptations. Each stage changes as little as possible relative to the previous one,
and an ablation separates the effect of the two adaptations. The retrained models are then evaluated with SzCORE on
the datasets they were not trained on. All modifications are listed in [What we changed](#what-we-changed).

## What is in this folder

| Item | Description |
|---|---|
| `stages.toml` | The stages, each with a name and the shell command it executes; `python run.py hassan2025_mreegwavenet <name>` |
| `requirements.txt` | Python dependencies, pinned to the versions used for the reported results (Section [Computing environment](#computing-environment)) |
| `config.yaml` | Data paths, patient selection, segment settings, the paper's training settings, and the retraining variants (`original`, `reproduced`, `ablation_volts`) |
| `upstream/` | The authors' code and released models, unmodified |
| `reproduce/` | Our code: `helpers.py` (annotations, preprocessing, segmentation, ECOD, metrics), `evaluate_released.py`, `build_windows.py`, `train_loso.py`, `trainer_reproduce.py` (the authors' trainer with our two adaptations), `compare.py` (comparison with Table B2 of the paper) and `summarize_variants.py` (mean over patients, per run and over runs, for every variant) |
| `szcore/` | `szcore_predict.py` (SzCORE predictions, one TSV per recording) and `install_epilepsy2bids.sh` (adds `epilepsy2bids` to `.venv` without changing numpy, torch, scipy or mne) |
| `experiments/` | Exploratory analyses: `pretrained_checks.ipynb` (input units, channel order, normalisation, annotation errors) |

Running the stages creates `results/` (our scores: `released/`, `original/`, `reproduced/`, `ablation_volts/`,
`comparison.csv`, `szcore/`) and, excluded from version control, `.venv` (the environment), `logs/`, the trained
`model.pt` files and the cache of training segments (`cache_dir`).

## Weights

| Models | Source | Location |
|---|---|---|
| Authors' released LOSO models (one per patient) | included in the authors' repository | `upstream/` |
| Our retrained models: `original`, `reproduced` (3 runs × 14 folds each), `ablation_volts` (1 run × 14 folds) | [Google Drive folder](https://drive.google.com/drive/folders/1CKZr5x2-ibh3NpPNxRs9DGcYxpGPMS7Y?usp=share_link) | `results/<variant>/PNXX_runN/model.pt` |

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1CKZr5x2-ibh3NpPNxRs9DGcYxpGPMS7Y?usp=share_link" -O results
```

With these weights, the retraining stages can be skipped: `evaluate-released`, `compare`, `summarize` and the SzCORE
stages use them directly.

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


## What we changed

| Change | Location | Justification |
|---|---|---|
| Annotation fixes: the seizure end time of PN00-3 (19.29.29) is read as 18.29.29; recording names in the annotation files are matched to the EDF files (e.g. `PN01.edf` vs `PN01-1.edf`); recordings spanning midnight are handled | `reproduce/helpers.py: parse_seizure_list, match_annotations` | The annotated end of the PN00-3 seizure is later than the end of the recording (18.57.13), implying a 61-minute seizure; we read it as an hour typo (60 s seizure). Unmatched names would leave seizures unlabelled |
| ECOD scores computed in chunks, without z-scoring | `reproduce/helpers.py: ecod_mask` | Memory use. ECOD depends only on the ranks of the features, which z-scoring does not alter; both implementations were verified to produce identical outputs |
| `tot_feat_len = 192` passed to `Model` | `reproduce/helpers.py: build_model` | Required by the model class but not found in documentation |
| **`reproduced` only:** input expressed in microvolts rather than volts | `config.yaml: variants` | The paper does not state the input units. The released models expect volts (on PN00-1, an F1 of 0.40 in volts; no positive prediction in microvolts). When retraining with inputs in volts (amplitudes of order 10⁻⁵), the running statistics of the batch normalisation layers did not match the training batches: for the same training batch, the loss in evaluation mode was many times the loss in training mode (PN17 in the ablation: ≈30,000 vs ≈700). Expressing the input in microvolts removed this discrepancy. The ablation `ablation_volts` quantifies the effect|
| **`reproduced` only:** early stopping retains the epoch with the lowest validation loss from the first epoch onwards | `reproduce/trainer_reproduce.py` | The paper (Section 5) describes keeping the best epoch. In the released trainer, the reference to the best model is updated only after the first `patience` epochs (30), whereas the comparison is made against the lowest validation loss over all epochs. If this minimum occurs within the first 30 epochs, the initial model is returned |

The `original` variant uses `upstream/trainer.py` and inputs in volts, without modification. The `ablation_volts`
variant uses `trainer_reproduce.py` (the paper's early stopping) with inputs in volts, for one run.


## Testing with SzCORE

**Models.** The 14 LOSO models of `reproduced`, run 0. On every dataset other than Siena, no single fold model can
be selected on a common validation set (each fold has its own validation patients), so the 14 models are combined
by majority vote: a segment is positive if more than half of the models predict p > 0.5, as in ESL's SzCORE entry
for EEGWaveNet.

**Prediction** (`szcore/szcore_predict.py`):
1. **Channels:** the 19 channels of the SzCORE BIDS montage (common-average reference, 256 Hz), in the paper's order.
2. **Preprocessing (same as training):** resampling to 500 Hz, FIR band-pass 1–60 Hz, 50 Hz notch, input in µV,
   non-overlapping 10 s segments.
3. **Decision:** majority vote of the 14 models (or the LOSO model on Siena), then ECOD per recording, as in the
   paper. 
   
   Touching seizure segments are merged into one event, since SzCORE scores events.
4. **No other post-processing.** 
CHB-MIT cannot be evaluated: its SzCORE version is bipolar, without the 19 referential electrodes the model needs
(as noted in the SzCORE challenge paper for referential models).


## Computing environment

All reported results were obtained on the EPFL RCP cluster (Linux, x86-64; NVIDIA V100 for training) with
Python 3.11, PyTorch 2.7.1 (CUDA 12.6), MNE 1.8.0, NumPy 1.24.4 and SciPy 1.11.4. 

PyTorch, MNE and NumPy match the
versions reported by the authors; Python 3.9 and scikit-learn 1.0.2 could not be used in this image, which does not
affect the computation (scikit-learn computes the AUC only). 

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
python run.py hassan2025_mreegwavenet train-reproduced    # retraining with our two adaptations
python run.py hassan2025_mreegwavenet train-ablation      # inputs in volts with the paper's early stopping (1 run)
python run.py hassan2025_mreegwavenet compare             # comparison with Table B2 of the paper
python run.py hassan2025_mreegwavenet summarize           # results table of every variant

python run.py hassan2025_mreegwavenet szcore-predict --dataset tuh     # SzCORE predictions (BIDS in data/bids/)
python run.py hassan2025_mreegwavenet szcore-score --dataset tuh       # SzCORE scores (shared scoring environment)
```

A large dataset can be split over `n` jobs with the environment variable
`SHARD=k/n` (`k = 0 … n−1`); the outputs are identical. With few CPU cores per job, set `OMP_NUM_THREADS=1`.