# SzCORE benchmark

We chose seizure-detection algorithms from recently published papers (2025-2026), reproduced them the way their authors ran them, then tested them on the [SzCORE benchmark](https://epilepsybenchmarks.com/benchmark/).
Each algorithm has its own folder with its own environment and stages, and its own README: what we changed in the authors' code and why, how our results compare with the paper, and the exact commands.

**Requirements.** Each algorithm's environment uses the Python version in its `stages.toml` (`python = ...`); if yours has another name, add `--python <path>` to its `setup`. All commands run from the repository root.

## Reproduce Our Results
See [Quick Start](#quick-start) for more command examples.

### Steps to run SzCORE evaluation:
1. Clone this repo to compute platform:
   ```bash
   git clone https://github.com/cheimatouihri/szCORE_benchmark.git
   ```
2. Download [pre-trained models](https://drive.google.com/drive/folders/1IwmECqfFLnN62ALqkQbFycMby6h0_PVW?usp=drive_link) from Google Drive into their algorithm's folder. Each algorithm's README says which files go where (e.g. `algorithms/shou2025_rocket/models/`, `algorithms/stiehl2026_bte/runs/`)
3. Copy datasets into `data/` (see [here](data/README.md) for details)
4. Set up model training/inference environment, e.g.: 
   ```bash
   python run.py shou2025_rocket setup
   ```
   **Note: We used different Python versions for different algorithms.** The algorithm's `stages.toml` file indicates which Python version we used with it.
5. Set up the scoring environment, once for all algorithms (Python 3.10 or newer; we used 3.12):
   ```bash
   python run.py shared setup
   ```
6. Use a model to write predictions, one TSV per recording (`--dataset` is a folder in `data/`: `siena`, `seizeit`, `dianalund`, `tusz` or `chbmit`), e.g.:
   ```bash
   python run.py shou2025_rocket szcore-predict --dataset siena --checkpoint models/detach_rocket_1203_115830_split_1.pkl
   ```
7. Score them with SzCORE's scorer, e.g.:
   ```bash
   python run.py shou2025_rocket szcore-score --dataset siena --checkpoint models/detach_rocket_1203_115830_split_1.pkl
   ```
   The scores are written to the algorithm's `results/szcore/<model>/<dataset>.json`.

### Steps to retrain models:
Same as the above, except skip step 2, and add the model training step between steps 4 and 5:

Run training, e.g.:
```bash
python run.py shou2025_rocket reproduce
```

Or for the baseline model:
```bash
python run.py cnn_baseline train
```
Some algorithms need data other than the SzCORE versions (e.g. `stiehl2026_bte` needs the original TUSZ v2.0.3); see their README.

## Algorithms

| Folder | Paper | Code |
|---|---|---|
| [`algorithms/cnn_baseline`](algorithms/cnn_baseline) | N/A | Ours, not based on a paper |
| [`algorithms/zhou2025_csbrain`](algorithms/zhou2025_csbrain) | Zhou, Y., Wu, J., Ren, Z., Yao, Z., Lu, W., Peng, K., Zheng, Q., Song, C., Ouyang, W., & Gou, C. (2025). CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding. NeurIPS 2025. arXiv:2506.23075. | The authors' code and necessary changes to reproduce it |
| [`algorithms/wang2025_eegmamba`](algorithms/wang2025_eegmamba) | Wang, J., Zhao, S., Luo, Z., Zhou, Y., Li, S., & Pan, G. (2025). EEGMamba: An EEG foundation model with Mamba. Neural Networks, 192, 107816. https://doi.org/10.1016/j.neunet.2025.107816 | The authors' code and necessary changes to reproduce it |
| [`algorithms/kotoge2025_evobrain`](algorithms/kotoge2025_evobrain) | Kotoge, R., Chen, Z., Kimura, T., Matsubara, Y., Yanagisawa, T., Kishima, H., & Sakurai, Y. (2025). EvoBrain: Dynamic multi-channel EEG graph modeling for time-evolving brain networks. Advances in Neural Information Processing Systems (NeurIPS 2025). arXiv:2509.15857. | The authors' code and necessary changes to reproduce it |
| [`algorithms/shou2025_rocket`](algorithms/shou2025_rocket) | Shou, Fransén & Uribarri, *Computationally Efficient and Generalizable Machine Learning Algorithms for Seizure Detection from EEG Signals*, NeurIPS 2025 TS4H workshop | The authors' code and necessary changes to reproduce it |
| [`algorithms/hassan2025_mreegwavenet`](algorithms/hassan2025_mreegwavenet) | K. M. Hassan, X. Zhao, H. Sugano and T. Tanaka, "MR-EEGWaveNet: Multiresolutional EEGWaveNet for Seizure Detection from Long EEG Recordings," *APSIPA Transactions on Signal and Information Processing*, vol. 14, no. 1, e32, 2025. doi:[10.1561/116.20250030](http://dx.doi.org/10.1561/116.20250030); arXiv:[2505.17972](https://arxiv.org/abs/2505.17972). | The authors' code and necessary changes to reproduce it |
| [`algorithms/stiehl2026_bte`](algorithms/stiehl2026_bte) | Stiehl et al., *Low-Density EEG for Seizure Detection: Evaluating CNN-RNN Architectures on a Behind-the-Ear Montage Setup*, arXiv:2606.11970 | Ours, from the paper (the authors published no code) |

## Repo Layout

```
README.md         this page
run.py            one command running stages on any of the algorithms: python run.py <algorithm> <stage>
data/             the datasets (not in the repository; see data/README.md)
shared/           SzCORE's scorer environment
eda/              dataset exploration (dataset statistics, signal quality)
analysis/         statistical comparison of the models on Dianalund
algorithms/
  <paper>/        one folder per paper/algorithms:
    README.md         the paper's method, what we changed and why, what changed for SzCORE, how to run
    stages.toml       the stages: each a name and the shell command run.py runs for it
    requirements.txt  the algorithm's Python packages
    config.yaml       the paper's settings, used for every run we report
    upstream/         the authors' code (when published)
    reproduce/        runs the paper's experiment and builds its tables
    szcore/           runs a trained model over a SzCORE dataset, for SzCORE's scorer
    experiments/      experiments
```

Running a stage adds `results/` (scores), `models/` (trained models) and the environment `.venv`.

## Quick Start

```bash
python run.py                                    # list the algorithms
python run.py shou2025_rocket                    # list its stages and options
python run.py shared setup                       # SzCORE's scorer, in its own environment
python run.py shou2025_rocket setup              # the algorithm's environment
python run.py shou2025_rocket reproduce          # the paper's experiment (needs TUSZ: see data/README.md)
python run.py shou2025_rocket szcore-predict --dataset siena --checkpoint models/detach_rocket_1203_115830_split_1.pkl
python run.py shou2025_rocket szcore-score --dataset siena --checkpoint models/detach_rocket_1203_115830_split_1.pkl
```

## Compute Platform

All compute jobs were run on EPFL's Research Computing Platform (RCP). All datasets used were provided to us by our host lab, the [Embedded Systems Lab](https://www.epfl.ch/labs/esl/).

