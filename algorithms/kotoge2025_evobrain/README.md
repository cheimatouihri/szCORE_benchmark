# Paper: Kotoge, Chen, Kimura, Matsubara, Yanagisawa, Kishima & Sakurai (NeurIPS 2025)

*EvoBrain: Dynamic multi-channel EEG graph modeling for time-evolving brain networks.* Advances in Neural Information
Processing Systems (NeurIPS 2025). arXiv: [2509.15857](https://arxiv.org/abs/2509.15857)

EvoBrain is a novel seizure detection algorithm based on Mamba with a graph convolutional network (GCN). Kotoge et al. elaborate a theoretical foundation for the expressivity benefit of choosing a time-then-graph graph neural network (GNN) architecture to map the temporal-spatial dependencies of EEG signals. It is important to note that our results from retraining EvoBrain are not directly comparable to the authors' due to a version difference in the training dataset: Kotoge et al. trained on the TUH (aka TUSZ) dataset version 1.5.2, which is no longer available. We trained on the latest version of the raw (original, non-BIDS) **TUH dataset, v2.0.6**.

The authors published their code ([Kotoge/EvoBrain](https://github.com/Kotoge/EvoBrain), MIT). This is a **reproduction of their
code**; every change we made to it is detailed in [What we changed](#what-we-changed).

## What is in this folder

| Item | What it is |
|---|---|
| `stages.toml` | The list of stages. Each has a name and the shell command it runs; `[defaults]` gives the values of its options. `python run.py kotoge2025_evobrain <name>` runs one |
| `requirements.txt` | The packages EvoBrain needs, plus SzCORE's `epilepsy2bids` |
| `upstream/` | The authors' code, with only the modifications needed to run it as part of our pipeline |
| `reproduce/` | Ours: `run_all.sh` runs preprocessing, training, and testing |

## The paper's method, as the code runs it

| Step | What happens | Where |
|---|---|---|
| Data | Training on TUH (aka TUSZ) dataset version 2.0.6. See note below.* | [not in repo] |
| Preprocessing | Segments data into 12-second and 60-second windows, resampled to 200 Hz, and labels based on annotations. For each window, computes short-term Fourier transform (STFT) log-amplitude and per-channel train-only mean/std for z-normalization. | `data/resample_signals.py`, `data/create_annotated_file_markers.py`, `data/preprocess_detection_modified.py` |
| Model | Time-then-graph architecture: a two-stream Mamba encodes each channel's temporal dynamics first, then a graph convolutional network (GCN) with Laplacian positional encoding models the spatial structure at each step | `main_modified.py` |
| Validation | TUH dataset: follow official split in original dataset | `data/create_annotated_file_markers.py` |
| Performance Metrics | AUROC, F1 | `main_modified.py` |

*NOTE: The EvoBrain authors used version 1.5.2 of the TUSZ dataset, which is no longer available. The version our host lab has and provided to us is the [current version](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/), 2.0.6. Therefore, we trained the model on version 2.0.6. Since errors are fixed in subsequent versions of the dataset, it is preferable to train  models on the latest version.

## What we changed

| Change | Where | Why |
|---|---|---|
| Relax pinned versions for some dependencies | `requirements.txt` (in `algorithms/kotoge2025_evobrain/`) | Version compatibility errors |
| File types for function `getSeizureTimes()` | `data/data_utils_modified.py` | Support training dataset TUH v2.0.6 instead of v1.5.2 |
| Script to generate annotated file markers | `data/create_annotated_file_markers.py` | Split into train/test sets and generate the annotated file markers with binary 0/1 (no seizure/seizure) labels that are hardcoded in the repo for the training dataset the authors' used. Necessary because we used a different version of the training dataset. |
| Filename parsing | `data/preprocess_detection_modified.py`, `data/dataloader_detection_modified.py` | Use our recreated annotated file markers instead of the ones hardcoded in the repo, because we used a different version of the training dataset |
| Filename parsing and z-normalization | `data/preprocess_detection_modified.py` | z-normalize changed training data in accordance with Section 4.2 of the paper |
| Comment out missing imports | `main_modified.py` | dataloader_chb and some baseline comparison models not included in upstream repo, leading to ImportError |
| Implement checkpoints | `main_modified.py` and `utils_modified.py` | Allow code to be automatically resumed on RCP |
| Use learning rate 1e-4 instead of default | Argument to `main_modified.py` | Match value reported in paper |

## How to run

From the repository root (`python run.py kotoge2025_evobrain` lists every stage and option):

```bash
python run.py kotoge2025_evobrain setup       # .venv with EvoBrain's packages
python run.py kotoge2025_evobrain reproduce   # the paper's experiment (needs the data listed above)
python run.py kotoge2025_evobrain setup-predict       # .venv with EvoBrain's packages for predicting
python run.py wang2025_eegmamba szcore-predict --dataset siena --checkpoint result_model/<name>.pth
python run.py wang2025_eegmamba szcore-score --dataset siena --checkpoint result_model/<name>.pth
```

**NOTE**: Due to software version compatibility requirements: **Python 3.9** must be used for the `setup` and `reproduce` (training) stages, and you must run the `setup-predict` stage to set up a secondary **Python 3.10** venv for the `szcore-predict` stage (to support dependency on `epilepsy2bids` library, which requires Python >= 3.10).

**NOTE**: To generate predictions from a pre-trained EvoBrain model, it is also necessary to copy the `args.json` into the same directory as the `best.pth.tar`. (Both provided on [Google Drive](https://drive.google.com/drive/u/2/folders/1I2qtMhepjl323tiaSsflJgMT-w-u9hqt).)

## References
```bibtex
@inproceedings{
    kotoge2025evobrain,
    title={EvoBrain: Dynamic Multi-Channel {EEG} Graph Modeling for Time-Evolving Brain Networks},
    author={Rikuto Kotoge and Zheng Chen and Tasuku Kimura and Yasuko Matsubara and Takufumi Yanagisawa and Haruhiko Kishima and Yasushi Sakurai},
    booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
    year={2025}
}
```