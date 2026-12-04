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

## What is in this folder

| Item | Description |
|---|---|
| `stages.toml` | The reproduction stages, each with a name and the shell command it executes; `python run.py hassan2025_mreegwavenet <name>` runs one |
| `requirements.txt` | Python dependencies. The authors report Python 3.9, PyTorch 2.7.1 and MNE 1.8.0 |
| `config.yaml` | Data paths, patient selection, the paper's training settings, and the two retraining variants (`original`, `reproduced`) |
| `upstream/` | The authors' code and released models, unmodified |
| `reproduce/` | Our code: `helpers.py` (annotations, preprocessing, segmentation, ECOD, metrics), `evaluate_released.py`, `build_windows.py`, `train_loso.py`, `trainer_fixed.py` (the authors' trainer with our corrections) and `compare.py` (comparison with Table B2 of the paper) |
| `experiments/` | Exploratory analyses: `pretrained_checks.ipynb` (input units, channel order, normalisation, annotation errors) |

Running the stages creates `results/` (our scores: `released/`, `original/`, `reproduced/`, `comparison.csv`) and,
excluded from version control, `.venv` (the environment), the trained `model.pt` files and the cache of training
segments (`cache_dir`).

## The paper's method, as the code runs it

| Step | Description | Location |
|---|---|---|
| Data | Siena Scalp EEG Database v1.0.0 (PhysioNet): 14 patients with annotated seizures, 512 Hz. The original EDF files are used, not the SzCORE version | `config.yaml: siena_dir` |
| Preprocessing | 19 channels of the 10–20 system in the order given in the paper; resampling from 512 to 500 Hz; FIR band-pass filter 1–60 Hz; notch filter at 50 Hz; input in volts | `reproduce/helpers.py: load_recording` |
| Model | MR-EEGWaveNet-2 (`MP = [10, 2]`): each 10 s segment and its five 2 s sub-segments are processed by depthwise temporal convolutions and channel-mixing convolution blocks; the features are concatenated and classified by a fully connected network | `upstream/architecture.py` |
| Training segments | Seizure segments lie entirely within a seizure, with a stride of 2 s (a seizure shorter than 10 s yields a single centred segment). Non-seizure segments are drawn from a random pool of 10 times the patient's number of seizure segments | `reproduce/build_windows.py` |
| Training | Adam optimiser (learning rate 10⁻³, re-initialised at every epoch); batch size 32; class-weighted cross-entropy for a 1:2 seizure:non-seizure ratio, resampled at every epoch; 70/30 training/validation split; at most 300 epochs with early stopping (patience 30) | `upstream/trainer.py`, `upstream/utils.py` |
| Cross-validation | LOSO over the 14 patients, repeated three times (seed 1000 × run index + patient number) | `reproduce/train_loso.py` |
| Evaluation | Each test recording is divided into non-overlapping 10 s segments; a segment is labelled as seizure if more than 50% of its duration overlaps an annotated seizure; decision threshold 0.5 | `reproduce/helpers.py: segment, run_patient` |
| Post-processing | ECOD, an unsupervised outlier detector, is fitted on each recording; a positive segment is retained only if its anomaly score is at least the mean score of the recording | `reproduce/helpers.py: ecod_mask`, `upstream/ECOD-example/` |
| Metrics | Segment-level precision, recall, specificity and F1, the AUC of the segment probabilities, and the detection rate (Det), the fraction of seizures with at least one correctly detected overlapping segment. Computed per patient, then averaged across patients | `reproduce/helpers.py: metrics` |

The following elements are specified neither by the paper nor by the released code and were defined by us: the
segment labelling rule (more than 50% overlap), the evaluation code (none was released), the size of the non-seizure
pool (chosen owing to memory constraints) and the random seeds.

## What we changed

| Change | Location | Justification |
|---|---|---|
| Annotation corrections: the seizure end time of PN00-3 (19.29.29) is read as 18.29.29; recording names in the annotation files are matched to the EDF files (e.g. `PN01.edf` vs `PN01-1.edf`); recordings spanning midnight are handled | `reproduce/helpers.py: parse_seizure_list, match_annotations` | The annotated end of the PN00-3 seizure is later than the end of the recording (18.57.13), implying a 61-minute seizure; we interpret it as an hour typo (60 s seizure). Unmatched names would leave seizures unlabelled |
| ECOD scores computed in chunks, without z-scoring | `reproduce/helpers.py: ecod_mask` | Memory use. ECOD depends only on the ranks of the features, which z-scoring does not alter; both implementations were verified to produce identical outputs |
| `tot_feat_len = 192` passed to `Model` | `reproduce/helpers.py: build_model` | Required by the model class but absent from the usage example in the authors' documentation |
| **`reproduced` only:** input expressed in microvolts rather than volts | `config.yaml: variants` | The paper does not state the input units. The released models expect volts (on PN00-1, an F1 of 0.40 in volts; no positive prediction in microvolts). When retraining with inputs in volts (amplitudes of order 10⁻⁵), the running statistics of the batch normalisation layers did not match the training batches: for the same training batch, the loss in evaluation mode was approximately seven times the loss in training mode. Expressing the input in microvolts removed this discrepancy |
| **`reproduced` only:** early stopping retains the epoch with the lowest validation loss from the first epoch onwards | `reproduce/trainer_fixed.py` | In the authors' trainer, the reference to the best model is updated only after the first `patience` epochs (30), whereas the comparison is made against the lowest validation loss over all epochs. If this minimum occurs within the first 30 epochs, the untrained initial model is returned. This occurred in our initial runs |

The `original` variant uses `upstream/trainer.py` and inputs in volts, without modification.

## Results on Siena

LOSO, after ECOD post-processing, mean over the 14 patients. Per-patient results are given in
`results/comparison.csv` and `results/comparison_f1.png`.

| | Pre (%) | Rec (%) | Spe (%) | F1 | AUC | Det |
|---|---|---|---|---|---|---|
| Paper, Table B2 (3 runs) | 28.7 | 79.7 | 95.1 | 0.336 | 0.942 | 0.94 |
| Released models (1 model per patient) | 15.9 | 64.8 | 92.1 | 0.191 | 0.896 | 0.94 |
| `original` | – | – | – | pending | – | – |
| `reproduced` (3 runs) | 33.3 | 55.2 | 97.9 | 0.351 | 0.843 | 0.81 |

- **Released models.** The released models perform below the reported values on 11 of 14 patients (Wilcoxon
  signed-rank test, p = 0.004), while largely preserving the ranking of patients (Spearman ρ = 0.77). Since the
  retrained models are evaluated with the same pipeline and reproduce the reported mean, the discrepancy is more
  plausibly explained by a difference between the released weights and the models underlying Table B2, or by an
  unreported preprocessing step, than by our evaluation. We intend to raise this question with the authors.
- **Retrained models.** With the corrections above, the mean F1 agrees with the reported value and the per-patient
  results are strongly correlated with it (ρ = 0.87). The error profile differs, however: precision and specificity
  are higher, whereas recall, AUC and detection rate are lower.
- **Patient PN11.** The retrained models fail on PN11 (F1 = 0), whose recordings are dominated by an electrode
  artifact on O1. Interpolating this channel restores performance (AUC 0.43 → 0.79). As this intervention was
  identified after inspecting the test results, it is excluded from the reported figures.
- **Limitations.** The sample comprises 14 patients, so the reported p-values are indicative. The released models
  consist of one model per patient, whereas the paper reports the mean of three runs. The restricted non-seizure
  pool may reduce the diversity of background activity seen during training. The `reproduced` results were obtained
  with an earlier, computationally equivalent version of these scripts and will be regenerated with the present
  code, together with `original`.

## Testing with SzCORE

TODO. The trained models will be evaluated on the SzCORE version of Siena (BIDS, 19 channels, common average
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

Folds with an existing `results.json` are skipped, so an interrupted run can be resumed.