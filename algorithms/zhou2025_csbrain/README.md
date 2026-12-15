# CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding - NeurIPS 2025

**Paper:** Y. Zhou et al., *CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding*, NeurIPS 2025 (arXiv:2506.23075).
**Code:** https://github.com/yuchen2199/CSBrain, copied unmodified into `upstream/` at commit `185aee5`.

CSBrain is a transformer EEG foundation model (12 layers, ~4.9M parameters) pretrained by masked reconstruction on ~9,000 h of TUH EEG (TUEG). Each layer alternates Cross-scale Spatiotemporal Tokenization (CST: temporal kernels {1, 3, 5} and convolutions per brain region) with Structured Sparse Attention (SSA: attention across windows and between brain regions). FFT spectral embedding is computed inside the model. 

For seizure detection the authors fine-tune the whole model on labelled seizure datasets (CHB-MIT, Siena) as binary classification of 10 s windows.

What we did:
1. **Check** the released Siena checkpoint on its test split (paper Table 11).
2. **Reproduce** the CHB-MIT fine-tuning (paper Table 10) from the published pretrained weights, with the authors' pipeline and settings, over 5 seeds.
3. **Benchmark** one fine-tuned CHB-MIT model with SzCORE on the BIDS datasets it was not trained on.

## What is in this folder

```
upstream/                      authors' code @ 185aee5, unmodified
reproduce/
  run_chbmit.sh                CHB-MIT: preprocessing -> input cache -> fine-tuning (all seeds)
  chbmit_process1.py, _2.py    CBraMod's CHB-MIT preprocessing (@ b9e9610), only the paths changed ("# [reproduce]")
  cache_chbmit.py              one-time cache of the authors' loader output (speed only, bit-identical inputs)
  finetune.py                  runs upstream/finetune_main.py unchanged, with parallel data loading (+ cache)
  run_all.sh                   Siena: preprocessing -> split JSONs -> fine-tuning
  siena_data_process.py        authors' Siena preprocessing, only the paths changed
  siena_json_generate.py       authors' split script: paths, streamed windows (byte-identical JSONs), paper's test split
  check_split.py               prints the split rule and the windows per patient/label in the JSONs
  evaluate_released.py         scores the released Siena checkpoint (all test patients, PN16+PN17, per patient)
szcore/
  szcore_predict.py            SzCORE predictions (one TSV per recording)
  install_epilepsy2bids.sh     adds epilepsy2bids to .venv without changing numpy/torch/scipy/mne
stages.toml                    stages for the repo's run.py
models/                        authors' weights
results/                       logs, fine-tuned checkpoints, SzCORE TSVs and scores
```
Generated data, logs, checkpoints and per-recording SzCORE outputs are not part of the repository (see `.gitignore`); the SzCORE scores (`results/szcore/seed0/<dataset>.json`) are.

## Setup

Python 3.11, PyTorch 2.5.1, CUDA 12.4 (the paper's versions and used the image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` on the EPFL RCP cluster, A100 40 GB).

```bash
cd algorithms/zhou2025_csbrain
python -m venv --system-site-packages .venv           # inside the PyTorch image, so torch comes from the image
.venv/bin/pip install -r requirements.txt             # authors' list (CBraMod's) + natsort, gdown, epilepsy2bids==0.0.7
```
or `python run.py zhou2025_csbrain setup` from the repository root.

## Weights

| file | source | put it in |
|---|---|---|
| `CSBrain.pth` (pretrained backbone) | [authors' Drive, `pth/`](https://drive.google.com/drive/folders/1-GsVVewRM0B93H08yts5m53yU2whxYvj?usp=sharing) (also in the upstream README) | `models/pth/` |
| released Siena checkpoint `epoch6_acc_0.81153_pr_0.47418_roc_0.91149.pth` | [authors' Drive, `pth_downtasks/finetune_CSBrain_siena/`](https://drive.google.com/drive/folders/1-GsVVewRM0B93H08yts5m53yU2whxYvj?usp=sharing) | `models/pth_downtasks/finetune_CSBrain_siena/` |
| our 5 CHB-MIT fine-tuned checkpoints (`seed0` … `seed4`) | [Google Drive folder](https://drive.google.com/drive/folders/1c2k7gNWYmF7t8hazSPOxh1XqRxup6M4w?usp=share_link) | `results/chbmit/seed<N>/` |


The authors' folder contains both `pth/` and `pth_downtasks/`; download it and move the two files to the locations above.

Download from the terminal:
```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1-GsVVewRM0B93H08yts5m53yU2whxYvj?usp=sharing" -O models      # authors' weights
gdown --folder "https://drive.google.com/drive/folders/1c2k7gNWYmF7t8hazSPOxh1XqRxup6M4w?usp=share_link" -O results/chbmit   # ours
```

## Data

Raw PhysioNet recordings (not BIDS) for the reproduction:
- CHB-MIT 1.0.0 (`chb01/` … `chb24/`), Siena Scalp EEG 1.0.0 (`PN00/` … `PN17/`).
- On RCP: `/ro/szcore/raw/physionet.org/files/{chbmit,siena-scalp-eeg}/1.0.0`.

SzCORE uses the BIDS versions in `<repo>/data/bids/<dataset>`.

## What we changed

No hyperparameter was tuned: all settings are the authors'. `upstream/` is unmodified; every difference from the
released code is listed here.

| Change | Location | Justification |
|---|---|---|
| CHB-MIT split of the released code (not the one in the paper's App. D.3) | `reproduce/chbmit_process2.py` (CBraMod) | Authors' runnable pipeline; its window counts match the paper's Table 1 (see [Split](#2-reproduction-on-chb-mit-paper-table-10)) |
| Siena: paper's test split (PN16 + PN17) instead of the released code's four patients | `reproduce/siena_json_generate.py` | The released checkpoint's scores match the paper's split (see section 1) |
| Siena split windows streamed instead of held in memory | `reproduce/siena_json_generate.py` | Memory (~61 GB otherwise); byte-identical JSONs, verified |
| Hard-coded data paths replaced | `reproduce/chbmit_process{1,2}.py` (lines marked `# [reproduce]`), `siena_data_process.py` | Run on our storage; no other change |
| DataLoader workers and a one-time input cache | `reproduce/finetune.py`, `reproduce/cache_chbmit.py` | Speed only (~16 min instead of ~3 h per epoch); bit-identical inputs and identical training, verified on synthetic data |
| CPU fallback for the authors' `.cuda()` calls | `reproduce/evaluate_released.py` | Runs without a GPU; no effect on results |
| SzCORE: bipolar pairs rebuilt from common-average channels, windows merged into events | `szcore/szcore_predict.py` | SzCORE input/output format; exact (see section 3) |

## 1. Released Siena checkpoint (paper Table 11)

```bash
SIENA_RAW=/ro/szcore/raw/physionet.org/files/siena-scalp-eeg/1.0.0 SIENA_OUT=/scratch/csbrain_data/siena \
SEEDS= bash reproduce/run_all.sh                      # preprocessing + split JSONs only
python reproduce/evaluate_released.py --ckpt models/pth_downtasks/finetune_CSBrain_siena/<file>.pth \
    --json_dir $SIENA_OUT/cross_subject_json
```
or, from the repository root, `python run.py zhou2025_csbrain prepare-siena` then `python run.py zhou2025_csbrain evaluate-released`.
`run_all.sh` needs the pretrained weights first (see [Weights](#weights)).

Authors' preprocessing: 29 channels, 0.1–75 Hz band-pass and 50 Hz notch at 512 Hz, 10 s windows (51,307 windows, as in the paper's Table 1), resampled to 200 Hz at load.

| test patients | BAcc | AUC-PR | AUROC |
|---|---|---|---|
| PN16 + PN17 (paper's split) | 0.8115 | 0.4738 | 0.9115 |
| PN13, PN14, PN16, PN17 (split in the released code) | 0.8544 | 0.6366 | 0.9549 |
| paper (mean of 5 seeds) | 0.7662 | 0.4871 | 0.9076 |

On PN16 + PN17 the scores match the checkpoint's file name, so it was tested on the paper's split; the released `json_generate.py` tests on four patients instead. `siena_json_generate.py` therefore uses the paper's split (test PN16 + PN17). 

This checkpoint needs 29 channels, more than the 19 of the SzCORE montage, so it is not used for SzCORE.

## 2. Reproduction on CHB-MIT (paper Table 10)

From the repository root:
```bash
python run.py zhou2025_csbrain reproduce-chbmit                 # all 5 seeds
python run.py zhou2025_csbrain reproduce-chbmit --seeds 2       # one seed (e.g. one job per seed)
```

| setting | default (in `stages.toml`) | meaning |
|---|---|---|
| `--chb_raw` | `/ro/szcore/raw/physionet.org/files/chbmit/1.0.0` | raw CHB-MIT folder |
| `--chb_out` | `/scratch/csbrain_data/chbmit` | preprocessed windows + cache (~310 GB, not in the repository) |
| `--seeds` | `0 1 2 3 4` | seeds to fine-tune |
| env `NUM_WORKERS` | 8 | data-loading processes (we used 14) |

We ran it on one A100 with 16 CPUs and 96 GB RAM: about 14 h per seed (50 epochs × ~16 min), plus a one-time preprocessing and cache step.
 
**Pipeline (authors', via CBraMod):** 16 bipolar channels at 256 Hz, no filtering, back-to-back 10 s windows. A window is labelled seizure if a seizure starts or ends inside it; extra seizure windows (5 s stride, ±1 s around each seizure) are added to every split. At load time each window is FFT-resampled to 2000 samples (200 Hz), reshaped to (16, 10, 200) and divided by 100. 

Windows: train 286,964 / val 23,065 / test 16,964 = 326,993 (same total as the paper's Table 1).
 
**Split.** We use the split of the released code (CBraMod's `process2.py`), which differs from the one listed in the paper's appendix D.3:
 
| | released code (used here) | paper, App. D.3 |
|---|---|---|
| train | chb01–chb20 (CBraMod's list skips chb12, chb13, chb17) | chb01–chb19 |
| validation | chb21–chb22 | chb20–chb21 |
| test | chb23–chb24 | chb22–chb23 |
 
We follow the released code because it is the authors' runnable pipeline and its window counts (326,993) match the paper's Table 1. Note that chb21 is the same patient as chb01, recorded 1.5 years later ([PhysioNet CHB-MIT](https://physionet.org/content/chbmit/1.0.0/)).

With this split, the validation set shares a patient with the training set; the test patients (chb23, chb24) do not appear in training or validation.
 
**Fine-tuning (authors' settings, not tuned):** full fine-tuning, MLP head, 50 epochs, batch 64, AdamW lr 1e-4, weight decay 0.05, dropout 0.1, cosine schedule to 1e-6, BCE loss. The checkpoint kept is the epoch with the best validation balanced accuracy (printed as "kappa increasing").

The test metrics are printed at the end and written into the file name.

**Speeding up (results identical):** `reproduce/finetune.py` adds DataLoader workers; `reproduce/cache_chbmit.py` stores the authors' loader output once as float32 (bit-identical inputs, checked) so each epoch takes ~16 min instead of ~3 h.

**Results** on test chb23–24: mean ± sample std over 5 seeds

| | Balanced acc. | AUC-PR | AUROC |
|---|---|---|---|
| Paper (Table 10) | 0.726 ± 0.012 | 0.516 ± 0.045 | 0.892 ± 0.032 |
| Ours | 0.721 ± 0.006 | 0.504 ± 0.062 | 0.834 ± 0.065 |

| seed | best epoch | val BAcc | test BAcc | test AUC-PR | test AUROC |
|---|---|---|---|---|---|
| 0 | 3 | **0.6496** | 0.7289 | 0.6094 | 0.9223 |
| 1 | 4 | 0.6348 | 0.7188 | 0.4890 | 0.7675 |
| 2 | 1 | 0.6347 | 0.7190 | 0.4965 | 0.7901 |
| 3 | 5 | 0.6196 | 0.7249 | 0.4760 | 0.8798 |
| 4 | 6 | 0.6446 | 0.7138 | 0.4471 | 0.8089 |

Balanced accuracy and AUC-PR are within the paper's standard deviation. AUROC is 0.058 lower and varies twice as much across seeds; the test set has only two patients (252 seizure windows). 

The best epoch is always among the first 6 of 50, with later epochs overfitting.

<img src="results/figures/csbrain_chbmit_overfitting.png" width="700"/>

*Fine-tuning on CHB-MIT (5 seeds in gray, mean in blue). The training loss keeps decreasing while the validation
balanced accuracy peaks within the first 6 epochs and then falls to ≈0.54; the authors' rule keeps the best
validation epoch (dots), so all kept checkpoints come from epochs 1–6. Figure: `reproduce/plot_overfitting.py`.*

## 3. SzCORE benchmark

**Model:** one model, as in the SzCORE benchmark: the CHB-MIT seed with the best **validation** balanced accuracy, seed 0 (chosen on validation chb21–22; nothing is selected or tuned on test or SzCORE data).

**Prediction** (`szcore/szcore_predict.py`):
1. **Channels:** the 16 bipolar pairs used in training are rebuilt from the 19 common-average BIDS channels (`shared/szcore_utils.py`). This is exact: (a − avg) − (b − avg) = a − b.
2. **Preprocessing (same as training):** back-to-back 10 s windows at 256 Hz, FFT resample to 2000 samples, reshape (16, 10, 200), divide by 100.
3. **Decision:** a window is seizure if sigmoid > 0.5 (the authors' threshold); touching seizure windows are merged into one event, since SzCORE scores events.
4. **No other post-processing** (the paper uses none). Window probabilities are saved in `results/szcore/seed0/<dataset>_probs/`.

```bash
# from the repo root; GPU recommended (Dianalund, 3,345 recordings: ~30 min on 4 A100 jobs); scoring takes a few minutes
python run.py zhou2025_csbrain szcore-predict --dataset siena
SHARD=0/4 python run.py zhou2025_csbrain szcore-predict --dataset tuh      # optional: split a dataset over n jobs (k = 0..n-1); outputs identical
python run.py zhou2025_csbrain szcore-score --dataset siena               # in the shared scoring env (shared/.venv-scoring)
```
On RCP the scoring venv was built in a `python:3.13` container, so `szcore-score` must run with that image.

**Results** (event-based, mean ± std over subjects; FP per 24 h):

| dataset | F1 | sensitivity | precision | FP / 24 h |
|---|---|---|---|---|
| Siena | 0.119 ± 0.161 | 0.287 ± 0.411 | 0.248 ± 0.311 | 13.9 ± 24.6 |
| SeizeIT | 0.038 ± 0.107 | 0.058 ± 0.171 | 0.042 ± 0.107 | 1.9 ± 2.6 |
| Dianalund | 0.079 ± 0.181 | 0.112 ± 0.270 | 0.110 ± 0.229 | 4.9 ± 17.8 |
| TUH * | 0.050 ± 0.174 | 0.048 ± 0.175 | 0.275 ± 0.412 | 4.2 ± 17.1 |
| CHB-MIT | training data (not scored) | | | |

\* TUSZ (SzCORE's TUH data) is part of TUEG, CSBrain's pretraining corpus; pretraining is self-supervised (no seizure labels). 

The model is conservative on every dataset: it detects few seizures (5–29%) but raises few false alarms (2–14 per
day), consistent with a model fine-tuned on CHB-MIT windows, where seizures are rare. Scores are far below the
window-level reproduction (balanced accuracy ≈0.72), which reflects both the change of dataset and the stricter
evaluation (whole recordings, events, unseen subjects). The large standard deviations come from large differences
between subjects: many subjects have no detection at all.

Sample-based scores are in `results/szcore/seed0/<dataset>.json`.