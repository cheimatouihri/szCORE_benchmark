# Paper: Kotoge, Chen, Kimura, Matsubara, Yanagisawa, Kishima & Sakurai (NeurIPS 2025)

*EvoBrain: Dynamic multi-channel EEG graph modeling for time-evolving brain networks.* Advances in Neural Information
Processing Systems (NeurIPS 2025). arXiv: [2509.15857](https://arxiv.org/abs/2509.15857)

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
| Data | Separate training on TUH (aka TUSZ) and CHB-MIT datasets | [not in repo] |
| Windows | 12-second and 60-second windows, resampled to 200 Hz | `data/resample_signals_modified.py` |
| Model | Time-then-graph architecture: a two-stream Mamba encodes each channel's temporal dynamics first, then a graph convolutional network (GCN) with Laplacian positional encoding models the spatial structure at each step | `main_modified.py` |
| Validation | TUH dataset: follow official split in original dataset; CHB-MIT dataset: (unspecified) random 15% of subjects used for testing | `data/create_annotated_file_markers.py` |
| Performance Metrics | AUROC, F1 | `main_modified.py` |

## What we changed

| Change | Where | Why |
|---|---|---|
| Relax pinned versions for some dependencies | `requirements.txt` | Version compatibility errors |
| Channels used in CHB-MIT dataset | `data/constants_modified.py` | Not included in upstream repo |
| Getting channels and seizure start/end times | `data/data_utils_modified.py` | Support starting from BIDS-compatible dataset format |
| Run different versions of `getOrderedChannels()` | `data/resample_signals_modified.py` | Support switching between TUH and CHB datasets |
| Script to generate "file markers" | `data/create_annotated_file_markers.py` | Split into train/test sets and generate the annotated "file markers" with binary 0/1 (no seizure/seizure) labels that are hardcoded in the repo for the TUH dataset |
| Filename parsing | `data/dataloader_detection_modified.py` | Support starting from BIDS-compatible dataset format |
| Filename parsing and z-normalization | `data/preprocess_detection_modified.py` | Support starting from BIDS-compatible dataset format, perform z-normalization on both TUH and CHB datasets |
| Remove missing imports | `main_modified.py` | dataloader_chb and some baseline comparison models not included in upstream repo |
| Modify number of Laplacian positional-encoding eigenvectors | `main_modified.py` | Allow code to work on graphs with fewer than 19 nodes (channels) |
| Implement checkpoints | `main_modified.py` and `utils_modified.py` | Allow code to be automatically resumed on RCP |

## How to run

From the repository root (`python run.py kotoge2025_evobrain` lists every stage and option):

```bash
python run.py kotoge2025_evobrain setup       # .venv with EvoBrain's packages
python run.py kotoge2025_evobrain reproduce   # the paper's experiment (needs the data listed above)
```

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