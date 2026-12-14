# SzCORE benchmark

We chose seizure-detection algorithms from recently published papers (2025-2026), reproduced the way their authors ran them, then tested on the [SzCORE benchmark](https://epilepsybenchmarks.com/benchmark/). 
Each algorithm has its own folder with its own environment and stages.

## Reproduce Our Results
See [Quick Start](#quick-start) for more command examples.

### Steps to run SzCORE evaluation:
1. Clone this repo to compute platform:
   ```bash
   git clone https://github.com/cheimatouihri/szCORE_benchmark.git
   ```
1. Download [pre-trained models](https://drive.google.com/drive/u/2/folders/1IwmECqfFLnN62ALqkQbFycMby6h0_PVW) from Google Drive and copy to their respective algorithm directories on compute platform (see [Repo Layout](#repo-layout) for more info)
2. Set up model training/inference environment, e.g.: 
   ```bash
   python run.py shou2025_rocket setup
   ```
   **Note: We used different Python versions for different algorithms.** The algorithm's `stages.toml` file indicates which Python version we used with it.
2. Set up scoring environment (note: works with python 3.12 image on RCP):
   ```bash
   python run.py shared setup
   ```
3. Use model to generate predictions, e.g.:
   ```bash
   python run.py shou2025_rocket szcore-predict --dataset siena --checkpoint models/<model>_<time>_split_<k>.pkl
   ```
4. Generate SzCORE scores, e.g.:
   ```bash
   python run.py shou2025_rocket szcore-score --dataset siena --checkpoint models/<model>_<time>_split_<k>.pkl
   ```

### Steps to retrain models:
1. Copy datasets into `data/` (see [here](data/README.md) for details)
2. Set up model training/inference environment, e.g.: 
   ```bash
   python run.py shou2025_rocket setup
   ```
3. Run training, e.g.:
   ```bash
   python run.py shou2025_rocket reproduce
   ```
   **Note: We used different Python versions for different algorithms.** The algorithm's `stages.toml` file indicates which Python version we used with it.
4. Follow steps above to run SzCORE evaluation, starting at step 4

## Algorithms

| Folder | Paper | Code |
|---|---|---|
| [`Baseline CNN`](algorithms/cnn_baseline) | N/A | Ours, not based on a paper |
| [`algorithms/zhou2025_csbrain`](algorithms/zhou2025_csbrain) | Zhou Y, et al. CSBrain: A Cross-scale Spatiotemporal Brain Foundation Model for EEG Decoding | TODO |
| [`algorithms/wang2025_eegmamba`](algorithms/wang2025_eegmamba) | Wang, J., Zhao, S., Luo, Z., Zhou, Y., Li, S., & Pan, G. (2025). EEGMamba: An EEG foundation model with Mamba. Neural Networks, 192, 107816. https://doi.org/10.1016/j.neunet.2025.107816 | The authors' code and necessary changes to reproduce it |
| [`algorithms/kotoge2025_evobrain`](algorithms/kotoge2025_evobrain) | Kotoge, R., Chen, Z., Kimura, T., Matsubara, Y., Yanagisawa, T., Kishima, H., & Sakurai, Y. (2025). EvoBrain: Dynamic multi-channel EEG graph modeling for time-evolving brain networks. Advances in Neural Information Processing Systems (NeurIPS 2025). arXiv:2509.15857. | The authors' code and necessary changes to reproduce it |
| [`algorithms/shou2025_rocket`](algorithms/shou2025_rocket) | Shou, Fransén & Uribarri, *Computationally Efficient and Generalizable Machine Learning Algorithms for Seizure Detection from EEG Signals*, NeurIPS 2025 TS4H workshop | The authors' code and necessary changes to reproduce it |
| [`algorithms/hassan2025_mreegwavenet`]() | K. M. Hassan, X. Zhao, H. Sugano and T. Tanaka, "MR-EEGWaveNet: Multiresolutional EEGWaveNet for Seizure Detection from Long EEG Recordings," *APSIPA Transactions on Signal and Information Processing*, vol. 14, no. 1, e32, 2025. doi:[10.1561/116.20250030](http://dx.doi.org/10.1561/116.20250030); arXiv:[2505.17972](https://arxiv.org/abs/2505.17972). | The authors' code and necessary changes to reproduce it |
| [`algorithms/stiehl2026_bte`](algorithms/stiehl2026_bte) | Stiehl et al., *Low-Density EEG for Seizure Detection: Evaluating CNN-RNN Architectures on a Behind-the-Ear Montage Setup*, arXiv:2606.11970 | Ours, from the paper (the authors published no code) |

## Repo Layout

```
README.md         this page
run.py            one command running stages on any of the algorithms: python run.py <algorithm> <stage>
data/             the datasets (not in the repository; see data/README.md)
shared/           SzCORE's scorer environment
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

Running a stage adds `results/` (our scores), `models/` and the environment `.venv`; only `results/` goes in git.

## Quick Start

```bash
python run.py                                    # list the algorithms
python run.py shou2025_rocket                    # list its stages and options
python run.py shared setup                       # SzCORE's scorer, in its own environment
python run.py shou2025_rocket setup              # the algorithm's environment
python run.py shou2025_rocket reproduce          # the paper's experiment (needs TUSZ: see data/README.md)
python run.py shou2025_rocket szcore-predict --dataset siena --checkpoint models/<model>_<time>_split_<k>.pkl
python run.py shou2025_rocket szcore-score --dataset siena --checkpoint models/<model>_<time>_split_<k>.pkl
```

## Compute Platform

All compute jobs were run on EPFL's Research Computing Platform (RCP). All datasets used were provided to us by our host lab, the [Embedded Systems Lab](https://www.epfl.ch/labs/esl/).

