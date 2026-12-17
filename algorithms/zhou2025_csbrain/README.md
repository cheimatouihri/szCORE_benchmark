# CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding - NeurIPS 2025

**Paper:** Y. Zhou et al., *CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding*, NeurIPS 2025 (arXiv:2506.23075).
**Code:** https://github.com/yuchen2199/CSBrain, copied unmodified into `upstream/` at commit `185aee5`.

CSBrain is a transformer EEG foundation model (12 layers, ~4.9M parameters) pretrained by masked reconstruction on
~9,000 h of TUH EEG (TUEG). Each layer alternates Cross-scale Spatiotemporal Tokenization (CST: temporal kernels
{1, 3, 5} and convolutions per brain region) with Structured Sparse Attention (SSA: attention across windows and
between brain regions). For seizure detection, the authors fine-tune the whole model on labelled seizure datasets
(CHB-MIT, Siena) as binary classification of 10 s windows.

What we did:
1. **Check** the released Siena checkpoint on its test split (paper Table 11).
2. **Reproduce** the CHB-MIT fine-tuning (paper Table 10) from the published pretrained weights, with the authors'
   pipeline and settings, over 5 seeds.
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
  plot_overfitting.py          the fine-tuning figure in section 2
szcore/
  szcore_predict.py            SzCORE predictions (one TSV per recording)
  install_epilepsy2bids.sh     adds epilepsy2bids to .venv without changing numpy/torch/scipy/mne (run by setup)
stages.toml                    stages for the repo's run.py
models/                        authors' weights (downloaded, not in the repository)
results/                       logs, fine-tuned checkpoints, SzCORE TSVs, scores and figures
```

Only the SzCORE scores (`results/szcore/seed0/<dataset>.json`) and the figures are in the repository; generated data,
logs, checkpoints and per-recording outputs are not (see `.gitignore`).

## Setup

| | |
|---|---|
| Environment | Python 3.11, PyTorch 2.5.1, CUDA 12.4 (the paper's versions), image `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` |
| Hardware | one NVIDIA A100 40 GB for fine-tuning |
| Packages | the authors' list (CBraMod's) + natsort, gdown; `setup` then adds `epilepsy2bids==0.0.7` without changing the other versions |
| Scoring | `szcore-score` uses the repository's shared environment `shared/.venv-scoring` (Python 3.12); in a container, run it with the `python:3.12` image |

## Weights

| File | Source | Location |
|---|---|---|
| `CSBrain.pth` (pretrained backbone) | [authors' Drive, `pth/`](https://drive.google.com/drive/folders/1-GsVVewRM0B93H08yts5m53yU2whxYvj?usp=sharing) (also in the upstream README) | `models/pth/` |
| released Siena checkpoint `epoch6_acc_0.81153_pr_0.47418_roc_0.91149.pth` | [authors' Drive, `pth_downtasks/finetune_CSBrain_siena/`](https://drive.google.com/drive/folders/1-GsVVewRM0B93H08yts5m53yU2whxYvj?usp=sharing) | `models/pth_downtasks/finetune_CSBrain_siena/` |
| our 5 CHB-MIT fine-tuned checkpoints (`seed0` … `seed4`) | [Google Drive folder](https://drive.google.com/drive/folders/1VBHd8WZ65JQgS32TXawzPdrO2F6Y_Ohj?usp=share_link) | `results/chbmit/seed<N>/` |

Our checkpoints are downloaded by the command in [How to run](#how-to-run). The authors' weights are only needed to
fine-tune or to evaluate the released checkpoint: download their folder and move the two files to the locations above.

## Data

- **SzCORE:** the BIDS datasets in `data/bids/<dataset>` (see the repository README).
- **Reproduction:** the raw PhysioNet recordings, CHB-MIT 1.0.0 (`chb01/` … `chb24/`) and Siena Scalp EEG 1.0.0
  (`PN00/` … `PN17/`). Set their paths with `--chb_raw` and `--siena_raw`, and the output folders with `--chb_out` and
  `--siena_out`; the defaults in `stages.toml` are our cluster paths.

## What we changed

No hyperparameter was tuned: all settings are the authors'. `upstream/` is unmodified; every difference from the
released code is listed here.

| Change | Location | Justification |
|---|---|---|
| CHB-MIT split of the released code (not the one in the paper's App. D.3) | `reproduce/chbmit_process2.py` (CBraMod) | Authors' runnable pipeline; its window counts match the paper's Table 1 (see [section 2](#2-reproduction-on-chb-mit-paper-table-10)) |
| Siena: paper's test split (PN16 + PN17) instead of the released code's four patients | `reproduce/siena_json_generate.py` | The released checkpoint's scores match the paper's split (see section 1) |
| Siena split windows streamed instead of held in memory | `reproduce/siena_json_generate.py` | Memory (~61 GB otherwise); byte-identical JSONs, verified |
| Hard-coded data paths replaced | `reproduce/chbmit_process{1,2}.py` (lines marked `# [reproduce]`), `siena_data_process.py` | Run on our storage; no other change |
| DataLoader workers and a one-time input cache | `reproduce/finetune.py`, `reproduce/cache_chbmit.py` | Speed only (~16 min instead of ~3 h per epoch); bit-identical inputs and identical training, verified on synthetic data |
| CPU fallback for the authors' `.cuda()` calls | `reproduce/evaluate_released.py` | Runs without a GPU; no effect on results |
| SzCORE: bipolar pairs rebuilt from common-average channels, windows merged into events | `szcore/szcore_predict.py` | SzCORE input/output format; exact (see section 3) |

## 1. Released Siena checkpoint (paper Table 11)

```bash
python run.py zhou2025_csbrain prepare-siena        # authors' preprocessing + split JSONs (needs the pretrained weights)
python run.py zhou2025_csbrain evaluate-released    # scores the released checkpoint
```

Authors' preprocessing: 29 channels, 0.1–75 Hz band-pass and 50 Hz notch at 512 Hz, 10 s windows (51,307 windows, as
in the paper's Table 1), resampled to 200 Hz at load.

| Test patients | BAcc | AUC-PR | AUROC |
|---|---|---|---|
| PN16 + PN17 (paper's split) | 0.8115 | 0.4738 | 0.9115 |
| PN13, PN14, PN16, PN17 (split in the released code) | 0.8544 | 0.6366 | 0.9549 |
| Paper (mean of 5 seeds) | 0.7662 | 0.4871 | 0.9076 |

On PN16 + PN17, the scores match the checkpoint's file name, so it was tested on the paper's split; the released
`json_generate.py` tests on four patients instead. `siena_json_generate.py` therefore uses the paper's split. This
checkpoint needs 29 channels, more than the 19 of the SzCORE montage, so it is not used for SzCORE.

## 2. Reproduction on CHB-MIT (paper Table 10)

```bash
python run.py zhou2025_csbrain reproduce-chbmit                 # all 5 seeds
python run.py zhou2025_csbrain reproduce-chbmit --seeds 2       # one seed (e.g. one job per seed)
```

`--chb_out` holds the preprocessed windows and cache (~310 GB). The environment variable `NUM_WORKERS` sets the
data-loading processes (default 8; we used 14). On one A100 with 16 CPUs and 96 GB RAM, each seed takes about 14 h
(50 epochs × ~16 min), plus a one-time preprocessing and cache step.

**Pipeline (authors', via CBraMod):** 16 bipolar channels at 256 Hz, no filtering, back-to-back 10 s windows. A window
is labelled seizure if a seizure starts or ends inside it; extra seizure windows (5 s stride, ±1 s around each
seizure) are added to every split. At load time, each window is FFT-resampled to 2000 samples (200 Hz), reshaped to
(16, 10, 200) and divided by 100. Windows: train 286,964 / val 23,065 / test 16,964 = 326,993 (the paper's Table 1).

**Split.** We use the split of the released code (CBraMod's `process2.py`), which differs from the one listed in the
paper's appendix D.3:

| | Released code (used here) | Paper, App. D.3 |
|---|---|---|
| Train | chb01–chb20 (CBraMod's list skips chb12, chb13, chb17) | chb01–chb19 |
| Validation | chb21–chb22 | chb20–chb21 |
| Test | chb23–chb24 | chb22–chb23 |

We follow the released code because it is the authors' runnable pipeline and its window counts match the paper's
Table 1. Note that chb21 is the same patient as chb01, recorded 1.5 years later
([PhysioNet CHB-MIT](https://physionet.org/content/chbmit/1.0.0/)): with this split, the validation set shares a
patient with the training set, while the test patients (chb23, chb24) appear in neither.

**Fine-tuning (authors' settings, not tuned):** full fine-tuning, MLP head, 50 epochs, batch 64, AdamW lr 1e-4,
weight decay 0.05, dropout 0.1, cosine schedule to 1e-6, BCE loss. The checkpoint kept is the epoch with the best
validation balanced accuracy (printed as "kappa increasing"); its test metrics are written into its file name.

**Results** on test chb23–24, mean ± sample std over 5 seeds:

| | Balanced acc. | AUC-PR | AUROC |
|---|---|---|---|
| Paper (Table 10) | 0.726 ± 0.012 | 0.516 ± 0.045 | 0.892 ± 0.032 |
| Ours | 0.721 ± 0.006 | 0.504 ± 0.062 | 0.834 ± 0.065 |

| Seed | Best epoch | Val BAcc | Test BAcc | Test AUC-PR | Test AUROC |
|---|---|---|---|---|---|
| 0 | 3 | **0.6496** | 0.7289 | 0.6094 | 0.9223 |
| 1 | 4 | 0.6348 | 0.7188 | 0.4890 | 0.7675 |
| 2 | 1 | 0.6347 | 0.7190 | 0.4965 | 0.7901 |
| 3 | 5 | 0.6196 | 0.7249 | 0.4760 | 0.8798 |
| 4 | 6 | 0.6446 | 0.7138 | 0.4471 | 0.8089 |

Balanced accuracy and AUC-PR match the reported values, while AUROC is 0.06 lower and varies more across seeds, which
the small test set (two patients, 252 seizure windows) makes likely. The best epoch is always among the first 6 of
50, with later epochs overfitting:

<img src="results/figures/csbrain_chbmit_overfitting.png" width="700"/>

*Fine-tuning on CHB-MIT (5 seeds in gray, mean in blue). The training loss keeps decreasing while the validation
balanced accuracy peaks within the first 6 epochs and then falls to ≈0.54; the authors' rule keeps the best
validation epoch (dots), so all kept checkpoints come from epochs 1–6. Figure: `reproduce/plot_overfitting.py`.*

## 3. SzCORE benchmark

**Model:** one model, as in the SzCORE benchmark: the CHB-MIT seed with the best **validation** balanced accuracy,
seed 0 (chosen on validation chb21–22; nothing is selected or tuned on test or SzCORE data).

**Prediction** (`szcore/szcore_predict.py`):
1. **Channels:** the 16 bipolar pairs used in training are rebuilt from the 19 common-average BIDS channels
   (`shared/szcore_utils.py`). This is exact: (a − avg) − (b − avg) = a − b.
2. **Preprocessing (same as training):** back-to-back 10 s windows at 256 Hz, FFT resample to 2000 samples, reshape
   (16, 10, 200), divide by 100.
3. **Decision:** a window is seizure if sigmoid > 0.5 (the authors' threshold); touching seizure windows are merged
   into one event, since SzCORE scores events.
4. **No other post-processing** (the paper uses none). Window probabilities are saved in
   `results/szcore/seed0/<dataset>_probs/`.

CHB-MIT is the training dataset and is not scored. TUSZ is part of TUEG, CSBrain's pretraining corpus
(self-supervised, without seizure labels). Results are reported in the project report; the scores are in
`results/szcore/seed0/<dataset>.json`.

## How to run

From the repository root, with the SzCORE datasets in `data/bids/<dataset>/`:

```bash
python run.py zhou2025_csbrain                    # lists every stage and what it does
python run.py zhou2025_csbrain setup              # environment, once
(cd algorithms/zhou2025_csbrain && gdown --folder "https://drive.google.com/drive/folders/1VBHd8WZ65JQgS32TXawzPdrO2F6Y_Ohj?usp=share_link" -O results/chbmit)
python run.py zhou2025_csbrain szcore-predict --dataset siena
python run.py zhou2025_csbrain szcore-score   --dataset siena
```

 The download contains the fine-tuned checkpoint used for SzCORE, so no fine-tuning is needed. Other datasets:
`seizeit`, `dianalund`, `tuh`.

A large dataset can be split over `n` jobs: run each job with `SHARD=k/n` (`k = 0 … n−1`), e.g.
`SHARD=0/4 python run.py zhou2025_csbrain szcore-predict --dataset tuh`. The predictions are the same as in a single
run, and recordings already predicted are skipped, so an interrupted run resumes. A single small shard is also a quick
check that everything runs: `SHARD=0/20` predicts 3 of Siena's 41 recordings.

To fine-tune yourself instead of downloading our checkpoints, put the authors'
`CSBrain.pth` in `models/pth/` (see [Weights](#weights)), set `--chb_raw` to the raw CHB-MIT data, and run:

```bash
python run.py zhou2025_csbrain reproduce-chbmit --chb_raw <raw CHB-MIT folder> --chb_out <output folder>
python run.py zhou2025_csbrain szcore-predict --dataset siena --checkpoint results/chbmit/seed0/<new checkpoint>.pth --tag retrained
```

Choose the seed with the best validation balanced accuracy (printed in `results/logs/chbmit_seed*.log`).
