# MR-EEGWaveNet: Hassan, Zhao, Sugano & Tanaka (APSIPA Trans. SIP 2025)

*MR-EEGWaveNet: Multiresolutional EEGWaveNet for Seizure Detection from Long EEG Recordings.*
APSIPA Transactions on Signal and Information Processing, vol. 14, no. 1, e32, 2025
(doi:[10.1561/116.20250030](http://dx.doi.org/10.1561/116.20250030); arXiv:[2505.17972](https://arxiv.org/abs/2505.17972)).

The authors released their code and pretrained models (commit `b7de950`, 16 August 2025), which are included
unmodified in `upstream/`. This folder reproduces their Siena experiment in three stages: (i) evaluation of the
released leave-one-subject-out (LOSO) models, (ii) retraining with the published training code, unchanged, and
(iii) retraining with two documented corrections. Each stage differs from the previous one in a single, justified
respect, so that differences in performance can be attributed. All modifications are listed in
[What we changed](#what-we-changed).

**Status.** Stages (i)–(iii) are complete. The ablation of the input scale and the SzCORE evaluation are pending.

## What is in this folder

| Item | Description |
|---|---|
| `stages.toml` | The reproduction stages, each with a name and the shell command it executes; `python run.py hassan2025_mreegwavenet <name>` runs one |
| `requirements.txt` | Python dependencies, pinned to the versions used for the reported results (Section [Computing environment](#computing-environment)) |
| `config.yaml` | Data paths, patient selection, segment settings, the paper's training settings, and the retraining variants (`original`, `reproduced`, `reproduced_volts`) |
| `upstream/` | The authors' code and released models, unmodified |
| `reproduce/` | Our code: `helpers.py` (annotations, preprocessing, segmentation, ECOD, metrics), `evaluate_released.py`, `build_windows.py`, `train_loso.py`, `trainer_reproduce.py` (the authors' trainer with our corrections) and `compare.py` (comparison with Table B2 of the paper) |
| `experiments/` | Exploratory analyses: `pretrained_checks.ipynb` (input units, channel order, normalisation, annotation errors) |

Running the stages creates `results/` (our scores: `released/`, `original/`, `reproduced/`, `comparison.csv`) and,
excluded from version control, `.venv` (the environment), `logs/`, the trained `model.pt` files and the cache of
training segments (`cache_dir`).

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
| **`reproduced` only:** input expressed in microvolts rather than volts | `config.yaml: variants` | The paper does not state the input units. The released models expect volts (on PN00-1, an F1 of 0.40 in volts; no positive prediction in microvolts). When retraining with inputs in volts (amplitudes of order 10⁻⁵), the running statistics of the batch normalisation layers did not match the training batches: for the same training batch, the loss in evaluation mode was approximately seven times the loss in training mode. Expressing the input in microvolts removed this discrepancy. The effect on performance is quantified by the ablation `reproduced_volts` (pending) |
| **`reproduced` only:** early stopping retains the epoch with the lowest validation loss from the first epoch onwards | `reproduce/trainer_reproduce.py` | In the authors' trainer, the reference to the best model is updated only after the first `patience` epochs (30), whereas the comparison is made against the lowest validation loss over all epochs. If this minimum occurs within the first 30 epochs, the untrained initial model is returned |
| **`reproduced` only:** execution on CUDA, Apple MPS or CPU; reporting of the evaluation-mode loss of a training batch | `reproduce/trainer_reproduce.py` | Training on Apple hardware, and the diagnostic underlying the change of input units. Neither modifies the optimisation |

The `original` variant uses `upstream/trainer.py` and inputs in volts, without modification.

## Results on Siena

LOSO, after ECOD post-processing, mean over the 14 patients. Per-patient results are given in
`results/comparison.csv` and `results/comparison_f1.png`.

| | Pre (%) | Rec (%) | Spe (%) | F1 | AUC | Det |
|---|---|---|---|---|---|---|
| Paper, Table B2 (3 runs) | 28.7 | 79.7 | 95.1 | 0.336 | 0.942 | 0.94 |
| Released models (1 model per patient) | 16.0 | 62.9 | 91.5 | 0.191 | 0.892 | 0.94 |
| `original` (3 runs) | 1.3 | 56.4 | 77.2 | 0.024 | 0.486 | 0.58 |
| `reproduced` (3 runs) | 32.0 | 55.0 | 98.0 | 0.341 | 0.848 | 0.83 |
| `reproduced_volts` (ablation, 1 run) | – | – | – | pending | – | – |

Statistical comparisons use the per-patient F1 (Wilcoxon signed-rank test; Spearman rank correlation with the paper).

- **Released models.** The released models perform below the reported values on 10 of 14 patients (p = 0.013),
  while largely preserving the ranking of patients (ρ = 0.74). Since the retrained models are evaluated with the same
  pipeline and reproduce the reported mean, the discrepancy is more plausibly explained by a difference between the
  released weights and the models underlying Table B2, or by an unreported preprocessing step, than by our
  evaluation. We intend to raise this question with the authors.
- **Published training code.** Retraining with the unmodified code yields chance-level models on every patient
  (mean AUC 0.486, range 0.41–0.55), with precision close to zero. This behaviour is consistent with the untrained
  initial model being returned by the early-stopping procedure described above.
- **Corrected retraining.** With the two corrections, the mean F1 (0.341) agrees with the reported value: we find no
  significant difference from the paper (7 patients above, 7 below; p = 0.54; ρ = 0.75). The corrected models
  outperform the released models on 12 of 14 patients (p = 0.001). The error profile differs from the paper's, with
  higher precision and specificity and lower recall, AUC and detection rate.
- **Non-seizure segments.** An earlier run on Apple hardware, which used a random pool of 10 times the number of
  seizure segments instead of all non-seizure segments, gave a comparable mean F1 (0.351; no significant difference,
  p = 0.86). Patient PN11, whose recordings contain a large electrode artifact on O1, failed in that run (F1 = 0) and
  is detected when all non-seizure segments are used (F1 = 0.12, AUC = 0.67). Interpolating O1 had also restored
  detection in the earlier run (AUC 0.43 → 0.79); as this intervention was identified after inspecting the test
  results, it is not part of any reported figure.
- **Limitations.** The sample comprises 14 patients, so the reported p-values are indicative. The released models
  consist of one model per patient, whereas the paper reports the mean of three runs. The effect of the input scale
  has not yet been isolated from that of the early-stopping correction (ablation pending).

## Computing environment

All reported results were obtained on the EPFL RCP cluster (Linux, x86-64; NVIDIA V100 for training) with
Python 3.11, PyTorch 2.7.1 (CUDA 12.6), MNE 1.8.0, NumPy 1.24.4 and SciPy 1.11.4. PyTorch, MNE and NumPy match the
versions reported by the authors; Python 3.9 and scikit-learn 1.0.2 could not be used in this image, which does not
affect the computation (scikit-learn computes the AUC only). On Apple silicon, individual segment predictions differ
slightly because of floating-point differences (PN00 with the released model: F1 0.479 vs 0.464 on RCP); all
compared results therefore come from the same environment.

## Testing with SzCORE

Pending. The trained models will be evaluated on the SzCORE version of Siena (BIDS, 19 channels, common average
reference, 256 Hz, resampled to 500 Hz): segment predictions will be converted to events, written as one TSV file per
recording, and scored with the SzCORE framework.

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
python run.py hassan2025_mreegwavenet compare             # comparison with Table B2 of the paper
```

Folds with an existing `results.json` are skipped, so an interrupted run can be resumed. The authors' trainer uses
eight data-loader workers, which require a large shared-memory segment in containers (`--large-shm` on RCP).
