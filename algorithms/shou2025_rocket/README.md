# Paper 2: Shou, Fransén & Uribarri (NeurIPS 2025 TS4H workshop)

*Computationally Efficient and Generalizable Machine Learning Algorithms for Seizure Detection from EEG Signals.*
The authors published their code ([zheyun-shou/eeg_seizure](https://github.com/zheyun-shou/eeg_seizure), MIT) and this
is a **reproduction of their code** and every change we
made to it is detailed in [What we changed](#what-we-changed).

## What is in this folder

| Item | What it is |
|---|---|
| `stages.toml` | The list of stages. Each has a name, the shell command it runs, and which environment it runs in; `[defaults]` gives the values of its options. `python run.py shou2025_rocket <name>` runs one |
| `requirements.txt` | The authors' packages (Python 3.10), plus SzCORE's `epilepsy2bids` |
| `config.yaml` | The paper's settings, used for every run we report. The authors' own config is `upstream/config.yaml` |
| `upstream/` | The authors' code, plus only the fixes needed to run it (one commit each) |
| `reproduce/` | Ours: `run_all.sh` runs the whole experiment, `aggregate.py` builds the paper's tables |
| `szcore/` | Ours: `szcore_predict.py` runs a model over every recording of a SzCORE dataset, for SzCORE's scorer |
| `experiments/` | Ours, beyond the paper: training on TUSZ converted to CHB-MIT's bipolar channels, testing on CHB-MIT; scoring one fold model at several thresholds and with both resampling methods |

Running the stages adds `results/` (our scores: `reproduction/`, `szcore/`, `experiments/`) and, not in git, `.venv`
(the environment), `models/` (trained models), `preprocessed/` (the authors' cache of training windows).


## The paper's method, as the code runs it

| Step | What happens | Where |
|---|---|---|
| Data | TUSZ (SzCORE version: 19 channels, average reference, 256 Hz) for training and testing; Siena, never trained on, for testing | `data/tusz/`, `data/siena/` |
| Labels | Seizures widened to whole 8 s blocks; gaps between seizures are *interictal*; recordings without seizures are *bckg* | `upstream/utils/new_dataloader.py: read_all_events` |
| Windows | 8 s at 128 Hz (19 × 1024 values), drawn seizure : interictal : bckg = 2 : 2 : 1, all of them (`data_size: 1.0`) | `create_balanced_epochs`, `load_epoch_data` |
| Folds | 5 folds by subject (`StratifiedKFold`, seed 42), each with the same share of subjects with seizures | `upstream/pipeline.py` |
| Models | Detach-ROCKET (MiniRocket, 10,000 features, pruned with SFD, ridge classifier); an ensemble of 8; catch22 + random forest (100 trees); STFT + SVM; EEGNet | `upstream/detach_rocket/`, `upstream/utils/`, `upstream/FFT.py` |
| Evaluation | Each fold's model runs over every whole test recording (back-to-back 8 s windows); touching seizure windows form one event; `timescoring` scores events (any overlap, 30 s / 60 s tolerance, merged when < 90 s apart) and seconds | `upstream/evaluate.py`, `upstream/evaluate_FFT.py` |
| Tables | Mean over a fold's recordings, then median (min - max) over the 5 folds | `reproduce/aggregate.py` |

## What we changed

| Change | Where | Why |
|---|---|---|
| Score each model on its own fold's test subjects | `upstream/evaluate.py` | It scored every model on fold 5's test subjects, i.e. training subjects of folds 1-4 |
| Imports, integer sampling rate, Siena subject list, fold from the model name | `upstream/evaluate_FFT.py` | It crashed on every recording and listed TUSZ's subjects for Siena |
| Removed an import of an unpublished module; reads the config named on the command line | `upstream/FFT.py` | `utils.new_pipeline` and `config_fft.yaml` were not published |
| scikit-learn random forest when cuML is missing | `upstream/utils/catch22_feature_analysis.py` | It could not start without an NVIDIA GPU |
| 100 trees (depth 16), not 200 | `upstream/utils/catch22_feature_analysis.py` | The paper's value; written in the code |
| 8 s windows, 8 ensemble models (published config: 10 s, 10) | `config.yaml` | The paper's values |
| EEGNet training | `upstream/utils/eegnet_classifier.py`, `upstream/pipeline.py` | Not published. The authors' `EEGModels.EEGNet` with the paper's hyperparameters (Appendix A), trained like the EEGNet authors' example: Adam, cross-entropy, batch 16, 100 epochs. Each window is z-scored per channel: with the example's signals × 1000, BatchNorm made the trained model predict almost no seizures |
| `--dataset CHBMIT` | `upstream/evaluate.py`, `upstream/evaluate_FFT.py` | Scoring on CHB-MIT (`experiments/`) |
| `data_size: 1.0`, no window cache (published config: 0.1, cache on) | `config.yaml` | With 0.1, D-ROCKET scores far below the paper on Siena (see below). The cache is never read back in cross-validation |
| Optional run name and fold: `pipeline.py <config> <model> <run> <fold>`, `FFT.py <config> <run> <fold>` | `upstream/pipeline.py`, `upstream/FFT.py` | To train each fold in its own cluster job, under one run name |

## Comparing with the paper

D-ROCKET, fold 1, events, averaged over the recordings with seizures (the paper: median over 5 folds):

| | Siena F1 / false alarms per 24 h | TUSZ F1 / false alarms per 24 h |
|---|---|---|
| Paper | 0.39 / 52 | 0.90 / 28 |
| `data_size: 0.1` (published config) | 0.26 / 103 | 0.77 / 33 |
| `data_size: 1.0` | 0.42 / 32 | 0.73 / 26 |

- **Averaging.** The paper's Figure 2 leaves out subjects without seizures, whose F1 is undefined. Averaged over all
  TUSZ recordings instead, each seizure-free recording with a false alarm scores F1 = 0 and pulls the mean down.
  `aggregate.py` prints both.
- **Training data** explains the Siena gap: with `data_size: 1.0` the model makes far fewer false alarms.
- **Not the cause** (fold 1, `experiments/threshold_resampling.py`): 10 s windows; FFT instead of polyphase
  resampling at evaluation; a higher decision threshold, which lowers TUSZ F1.
- **Still open: TUSZ F1** (0.73 against 0.90). The paper used 459 subjects (1,134 recordings with seizures, 4,585
  without); the SzCORE TUSZ we have holds 675. Which subjects and folds they used is not published.

## Testing with SzCORE

`szcore/szcore_predict.py` runs a fold model over every recording of a SzCORE dataset and writes one TSV of detected
seizures per recording, with the same windows and predictions as `evaluate.py`. SzCORE's scorer (`szcore-score`)
then scores them. Its numbers are not the paper's:

| | Paper (`evaluate.py`, `aggregate.py`) | SzCORE (`szcore_evaluation`) |
|---|---|---|
| A 12-min seizure | 1 event (split only past 100,000 s) | 3 events (split every 5 min) |
| Metrics computed | Per recording, then averaged over the fold's recordings | Per subject (hits, misses and false alarms added up over its recordings), then averaged over subjects |
| Reported number | Median (min - max) over the 5 fold models, by `aggregate.py` | One score per model; the median over the 5 fold models is not computed for you |

- Test the fold models only on Siena: on TUSZ they would be scored on their own training subjects.
- CHB-MIT cannot be scored this way: it is bipolar, and the models need the 19 average-referenced channels.

## How to run

From the repository root (`python run.py shou2025_rocket` lists every stage and option):

```bash
python run.py shou2025_rocket setup                       # .venv with paper 2's packages (Python 3.10)
python run.py shared setup                                # SzCORE's scorer, in its own environment
python run.py shou2025_rocket reproduce                   # the paper's experiment (needs data/tusz, data/siena)
python run.py shou2025_rocket szcore-predict --dataset siena --checkpoint models/<model>_<time>_split_<k>.pkl
python run.py shou2025_rocket szcore-score --dataset siena --checkpoint models/<model>_<time>_split_<k>.pkl
```
