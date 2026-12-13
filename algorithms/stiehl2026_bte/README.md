# Paper 1: Stiehl et al. (arXiv:2606.11970)

*Low-Density EEG for Seizure Detection: Evaluating CNN-RNN Architectures on a Behind-the-Ear Montage Setup.*
The authors did not publish code, so this is **our implementation from the paper's text** (there is no `upstream/`).
Where the paper is not specific, our choices are listed below. It was moved here from its own repository (`LD_EEG`,
commit `8d50f16`) with no change to the method.

## What is in this folder

| File | Paper | What it does |
|---|---|---|
| `stages.toml` | – | What each `python run.py stiehl2026_bte <stage>` runs |
| `preprocess.py` | II-A, II-B | Adults (≥ 18 y) and recordings ≥ 3 s from the official train/dev/eval splits; picks P7, T7, P8, T8 (T5, T3, T6, T4 in TUH naming); resamples to 256 Hz; 60 Hz notch; zero-phase 1st-order 1 Hz high-pass and 4th-order 25 Hz low-pass; 2 s windows (1.5 s hop for train, 2 s for dev/eval); plausibility check; labels from `.csv_bi`, seizure types from `.csv` |
| `train.py` | II-B to II-E, III | Average/bipolar montage and log power spectrum on the fly; 5–95 % robust scaler + clip to [-0.5, 0.5]; random left-right flip; the four architectures; AdamW 1e-3, ReduceLROnPlateau (patience 50), batch 256, class weights 1:10; checkpoint by robust AUC = μ − 0.5σ over 3 epochs; dev-optimal threshold → BACC/sens/spec/AUC on dev and eval; per-type sensitivity at ~75 % specificity |
| `szcore_predict.py` | – | SzCORE test (not in the paper): runs a trained model (`runs/<run>`) over every recording of a SzCORE dataset, same signal path and inputs as above, threshold from `results.json`, and writes one events TSV per recording for SzCORE's scorer |
| `report.py` | Tables I–IV | Collects `runs/*/results.json` into markdown tables (`runs/report.md`) |
| `run_all.sh` | all | Preprocessing, the six configurations, two extra CNN-Merged seeds, report |
| `requirements.txt` | – | The packages, pinned to the versions it was tested with (Python 3.13) |

Running it adds `.venv` (the environment), `preprocessed/` (the windows) and `runs/` (models, logs, results). None
of them go in git.

## Data

It needs the **original TUSZ v2.0.3**, not the SzCORE version in `data/tusz` that paper 2 uses: the paper relies on
the official train/dev/eval split, the `.csv_bi` / `.csv` labels and the patients' ages, which the SzCORE version does
not keep. Put it in `data/tusz_v2.0.3/` (it contains `edf/train`, `edf/dev`, `edf/eval`); see `data/README.md`.

## How to run

From the repository root (`python run.py stiehl2026_bte` lists every stage and option):

```bash
python run.py stiehl2026_bte setup                            # .venv with paper 1's packages (Python 3.13)
python run.py stiehl2026_bte reproduce                        # the paper's experiment (needs data/tusz_v2.0.3)
python run.py stiehl2026_bte preprocess                       # or step by step: the windows once,
python run.py stiehl2026_bte train --model lstm --montage bip # then one model at a time,
python run.py stiehl2026_bte report                           # then the tables
```

Extra training options go in `--args`, e.g. `--args "--epochs 300 --patience 100"`. Each model writes
`runs/<model>_<input>_s<seed>/` with `history.csv` (per-epoch loss, dev AUC, robust AUC, lr), `best.pt`, `last.pt`,
`pred.npz` (dev/eval probabilities) and `results.json`.

**Resuming.** After every epoch, `train.py` saves its whole state to `last.pt` (model, optimiser, scheduler, AUC
history, random number generators). Run it again with the same options and it continues after the last finished epoch,
with the same result as an uninterrupted run. This matters on clusters such as RCP, which can stop and restart long
jobs. To start a model over, delete its folder in `runs/`.

`preprocess.py` stores windows as float16 (4 KB per window) and `train.py` reads them memory-mapped, so the train
split does not need to fit in RAM. If epochs are slow because of storage, `--ram` loads them into memory once
(4 KB of memory per window). On a cluster, give `preprocess.py` the job's core count with `WORKERS=<n>`: a container
sees every core of the node, and one process per core can run out of memory. The paper trains 1000 epochs on an A100. On CPU, the LSTM over 512 time steps takes
about 80 s per epoch for just 2,000 windows, so the real corpus needs a CUDA GPU (`train.py` uses one when present).
Apple-GPU (MPS) is not used because its LSTM kernel crashes on macOS 14.

**Status:** checked end to end on synthetic data only; not yet run on TUSZ v2.0.3.

## Choices where the paper is not specific

- **Robust scaler**: per-channel 5th/50th/95th percentiles fitted once on 20,000 training windows, i.e.
  `(x − median) / (q95 − q5)`, not per window. Clipping to ±0.5 then cuts roughly at the 5th/95th percentiles. The
  paper may mean per-window scaling, which would remove amplitude information: the most consequential ambiguity.
- **Plausibility check**: applied to the four referential channels after filtering. All montages and the spectrum then
  use the same windows: a window is dropped if any channel's std is above 5000 µV or all four are ≤ 0.01 µV.
- **Window labels**: seizure if ≥ 50 % of the window is annotated `seiz`. Train/dev windows must be ≥ 50 % annotated
  (seiz or bckg); in eval, unannotated time counts as background.
- **Spectrum**: `log(|rfft|² + 1e-6)` of the unscaled average montage (4 × 257 bins), z-scored per channel and bin with
  training statistics.
- **Flip augmentation**: applied on the fly with probability 0.5 per window (P7↔P8, T7↔T8), not by duplicating the set.
- **Layers**: dropout is 0.3, 0.3, 0.4 in the time CNN (the paper writes p ∈ {0.3, 0.4}, which may instead be the
  values they searched over). The GRU variant is also 2-layer bidirectional. CNN-FT uses 32, 64, 128 and 128 filters
  and adaptive pooling to 8 bins (1024 features). CNN-Merged's time branch is the LSTM one. There is no pooling before
  the RNN.
- **Model selection**: the robust AUC is computed over a centred 3-epoch window (population std). The checkpoint is the
  centre epoch, and the LR scheduler steps on dev AUC. `--patience` (default off) stops training early.
- **Thresholds**: the BACC threshold maximises sens + spec on dev. Table IV uses the 75th percentile of eval background
  scores, and focal = FNSZ + CPSZ, generalized = GNSZ + TNSZ + TCSZ + ABSZ, as in the paper's note.
- **Tracking**: per-epoch CSV logs instead of MLflow.
