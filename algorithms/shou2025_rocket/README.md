# Shou, Fransén & Uribarri (NeurIPS 2025 TS4H workshop)

*Computationally Efficient and Generalizable Machine Learning Algorithms for Seizure Detection from EEG Signals.*
The authors published their code ([zheyun-shou/eeg_seizure](https://github.com/zheyun-shou/eeg_seizure), MIT). This
folder is **their code**, with the changes we needed to run and reproduce it, each listed in
[What we changed](#what-we-changed).

## What is in this folder

| Item | What it is |
|---|---|
| `stages.toml` | The stages `python run.py shou2025_rocket <stage>` runs, and the defaults of their options |
| `requirements.txt` | The authors' packages (Python 3.10), plus SzCORE's `epilepsy2bids` |
| `config.yaml` | The paper's settings, used for every run we report. The authors' own config is `upstream/config.yaml` |
| `upstream/` | The authors' code, with our changes |
| `reproduce/` | Ours: `run_all.sh` runs the whole experiment, `aggregate.py` builds the paper's tables |
| `szcore/` | Ours: `szcore_predict.py` writes SzCORE's TSVs with one model, `summary.py` averages the 5 folds' scores, `slim_model.py` makes the small models we share |
| `experiments/` | Ours, beyond the paper: training on TUSZ in CHB-MIT's bipolar montage; one fold model at several thresholds and with both resampling methods |

Running the stages adds `.venv` (the environment), `models/` (trained models), `preprocessed/` (the authors' window
cache) and `results/` (`reproduction/`, `szcore/`, `experiments/`).

## The paper's method, as the code runs it

| Step | What happens | Where |
|---|---|---|
| Data | TUSZ (SzCORE version: 19 channels, average reference, 256 Hz, 675 subjects) to train and test; Siena, never trained on, to test | `data/tusz/`, `data/siena/` |
| Labels | Seizures widened to whole 8 s blocks; gaps between seizures are *interictal*; recordings without seizures are *bckg* | `upstream/utils/new_dataloader.py: read_all_events` |
| Windows | 8 s at 128 Hz (19 × 1024 values), drawn seizure : interictal : bckg = 2 : 2 : 1 | `create_balanced_epochs`, `load_epoch_data` |
| Folds | 5 folds by subject (`StratifiedKFold`, seed 42), each with the same share of subjects with seizures | `upstream/pipeline.py` |
| Models | Detach-ROCKET (MiniRocket, 10,000 kernels, pruned with SFD, ridge classifier); an ensemble of 8 of them; catch22 + random forest; STFT + SVM; EEGNet | `upstream/detach_rocket/`, `upstream/utils/`, `upstream/FFT.py` |
| Evaluation | Each fold's model runs over every whole test recording in back-to-back 8 s windows; touching seizure windows form one event; `timescoring` scores events (any overlap, 30 s / 60 s tolerance, merged when < 90 s apart) and seconds | `upstream/evaluate.py`, `upstream/evaluate_FFT.py` |
| Tables | Mean over a fold's recordings, then median (min–max) over the 5 folds | `reproduce/aggregate.py` |

## What we changed

| Change | Where | Why |
|---|---|---|
| Each fold's model is scored on its own fold's test subjects | `upstream/evaluate.py` | The published script scored every model on fold 5's test subjects, which are training subjects of folds 1–4 |
| Fixed imports, integer sampling rate, Siena subject list, fold read from the model name | `upstream/evaluate_FFT.py` | It crashed on every recording, used fold 1 for every model and listed TUSZ's subjects for Siena |
| Removed the import of an unpublished module; reads the config given on the command line | `upstream/FFT.py` | `utils.new_pipeline` and `config_fft.yaml` were not published |
| scikit-learn random forest when cuML is missing; 100 trees, depth 16 | `upstream/utils/catch22_feature_analysis.py` | cuML needs an NVIDIA GPU; 100 trees is the paper's value (the code had 200) |
| 8 s windows, 8 ensemble models | `config.yaml` | The paper's values (the published config had 10 s and 10) |
| `data_size: 1.0`: all balanced windows | `config.yaml` | The published 0.1 scores far below the paper on Siena (see [Comparing with the paper](#comparing-with-the-paper)) |
| No window cache | `config.yaml` | Cross-validation never reads it back, and with all windows it takes tens of GB |
| EEGNet training | `upstream/utils/eegnet_classifier.py`, `upstream/pipeline.py` | Not published. We use the authors' `EEGModels.EEGNet` with the paper's hyperparameters (Appendix A), trained as in the EEGNet authors' example: Adam, cross-entropy, batch 16, 100 epochs. Each window is z-scored per channel: without it, BatchNorm made the trained model predict almost no seizures |
| Optional run name and fold: `pipeline.py <config> <model> <run> <fold>`, `FFT.py <config> <run> <fold>` | `upstream/pipeline.py`, `upstream/FFT.py` | To train each fold as its own cluster job, under one run name |
| `--dataset CHBMIT` | `upstream/evaluate.py`, `upstream/evaluate_FFT.py` | For the CHB-MIT experiment in `experiments/` |

The paper does not fix random seeds, so a retrained model will not match ours exactly.

## Comparing with the paper

Event-based F1, median over the 5 folds, on recordings with seizures only (as the paper's Figure 2):

| D-ROCKET | Siena F1 / false alarms per 24 h | TUSZ F1 |
|---|---|---|
| Paper | 0.39 / 52 | 0.90 |
| Ours | 0.42 / 48 | 0.73 (folds 0.71–0.81) |

Siena is reproduced for four of the five models; EEGNet only partly (0.20 against 0.43). On TUSZ all five models score
0.15–0.25 below the paper, with a similar false-alarm rate. What we found:

- **Different data.** The paper used 459 TUSZ subjects (1,134 recordings with seizures, 4,585 without). The SzCORE
  TUSZ has 675. The paper's subject list is not published, and its folds depend on the order the files are read, so
  even the same subjects would give different folds.
- **Leakage in the published evaluation.** Scoring every fold model on fold 5's subjects, as the published script
  does, raises TUSZ F1 by 0.08. It does not explain the whole gap: the paper's lowest fold (0.87) is still above ours.
- **`data_size` explains the Siena gap.** With the published 0.1, D-ROCKET scores 0.30 with 86 false alarms per day
  on Siena; with all windows, 0.42 with 48.
- **Ruled out** (`experiments/threshold_resampling.py`): 10 s windows, FFT instead of polyphase resampling, and the
  decision threshold.
- **Averaging.** Averaged over all TUSZ recordings, F1 drops to about 0.26: a seizure-free recording with one false
  alarm scores F1 = 0. `aggregate.py` prints both averages.

## Testing with SzCORE

`szcore/szcore_predict.py` runs one fold model over every recording of a dataset, with the same windows and
predictions as `evaluate.py`, and writes one TSV of detected seizures per recording. SzCORE's scorer then scores them
(`szcore-score`), and `szcore-summary` averages the 5 folds. That average is the number in our report.

- We test on **Siena, SeizeIT and Dianalund**, never on TUSZ, because every TUSZ subject is in some fold's training
  set. CHB-MIT cannot be tested: it is bipolar, and the models need the 19 average-referenced channels.
- SzCORE scores differently from the paper. It computes each metric per subject, summing over its recordings, then
  averages over subjects, and it splits seizures longer than 5 min. The paper averages per recording. On Siena, the
  same D-ROCKET predictions score F1 0.42 with the paper's evaluation and 0.29 with SzCORE.
- **Run time.** Dianalund has 3,345 recordings and takes the longest. catch22 is by far the slowest model, because
  its features are computed on the CPU one window at a time; we tested it on Siena only.

## Our trained models

Download them from the [Google Drive](https://drive.google.com/drive/u/2/folders/1IwmECqfFLnN62ALqkQbFycMby6h0_PVW)
into `algorithms/shou2025_rocket/models/`. Each model is 5 files, `<model>_split_1.pkl` to `_split_5.pkl`, one per
fold, each with its `_config.yaml`:

| Model | Files |
|---|---|
| D-ROCKET | `detach_rocket_1203_115830_split_<k>.pkl` |
| D-ROCKET ensemble | `detach_ensemble_1208_092456_split_<k>.pkl` |
| EEGNet | `EEGNet_1208_092456_split_<k>.pkl` |
| STFT + SVM | `fft_1208_092456_split_<k>.pkl` |
| catch22 + RF | `catch22_1208_092456_split_<k>.pkl` |

The D-ROCKET and ensemble files are **slim copies**: `fit` keeps the training set's features in the model
(`_feature_matrix`, 4.6 GB per D-ROCKET, 36 GB per ensemble), and `predict` never uses them. `szcore/slim_model.py`
removes them, and checks that the copy predicts exactly like the original.

## How to run

Run all commands from the repository root. `python run.py` needs Python 3.11 or newer.

```bash
python run.py shou2025_rocket setup                        # .venv with the paper's packages; needs python3.10
python run.py shared setup                                 # SzCORE's scorer, once for all algorithms
```

If your Python 3.10 has another name, add `--python <path>` to `setup`.

**Test our models with SzCORE** (put them in `models/` first; datasets in `data/`, see `data/README.md`):

```bash
python run.py shou2025_rocket szcore-predict --dataset siena --checkpoint models/detach_rocket_1203_115830_split_1.pkl
python run.py shou2025_rocket szcore-score   --dataset siena --checkpoint models/detach_rocket_1203_115830_split_1.pkl
```

All 5 folds of one model on one dataset, then the averages:

```bash
for k in 1 2 3 4 5; do for s in szcore-predict szcore-score; do python run.py shou2025_rocket $s --dataset siena --checkpoint models/detach_rocket_1203_115830_split_$k.pkl; done; done
python run.py shou2025_rocket szcore-summary
```

`szcore-predict` skips recordings that already have a TSV, so a stopped run picks up where it left off. Predictions
go to `results/szcore/<model>_split_<k>/<dataset>/`, scores to `results/szcore/<model>_split_<k>/<dataset>.json`, and
the averages to `results/szcore/summary.md`.

**Retrain and reproduce the paper** (needs `data/tusz` and `data/siena`):

```bash
python run.py shou2025_rocket reproduce
```

This trains all 5 models × 5 folds into `models/`, scores every fold on its TUSZ test subjects and on Siena, and
writes the paper's tables to `results/reproduction/summary.md`. It runs everything in sequence. We instead ran each
model and fold as its own job (`upstream/pipeline.py config.yaml <model> <run> <fold>`) on a V100 GPU, or on CPU
for catch22, STFT and EEGNet.
