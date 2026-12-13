# SzCORE benchmark

Seizure-detection algorithms from published papers, reproduced the way their authors ran them, then tested on the
[SzCORE benchmark](https://epilepsybenchmarks.com/benchmark/). Each algorithm has its own folder with its own
environment and stages.

## Algorithms

| Folder | Paper | Code | Status |
|---|---|---|---|
| [`algorithms/shou2025_rocket`](algorithms/shou2025_rocket) | Shou, Fransén & Uribarri, *Computationally Efficient and Generalizable Machine Learning Algorithms for Seizure Detection from EEG Signals*, NeurIPS 2025 TS4H workshop | The authors' code and necessary changes to reproduce it | Reproduced on TUSZ and Siena; tested on SzCORE (Siena, SeizeIT) |
| [`algorithms/stiehl2026_bte`](algorithms/stiehl2026_bte) | Stiehl et al., *Low-Density EEG for Seizure Detection: Evaluating CNN-RNN Architectures on a Behind-the-Ear Montage Setup*, arXiv:2606.11970 | Ours, from the paper (the authors published no code) | Reproduced on TUSZ v2.0.3; tested on SzCORE (Siena, SeizeIT) |
| [`algorithms/wang2025_eegmamba`](algorithms/wang2025_eegmamba) | Wang, J., Zhao, S., Luo, Z., Zhou, Y., Li, S., & Pan, G. (2025). EEGMamba: An EEG foundation model with Mamba. Neural Networks, 192, 107816. https://doi.org/10.1016/j.neunet.2025.107816 | The authors' code and necessary changes to reproduce it | TODO: actually reproduce using full CHB-MIT dataset, then test on benchmark |
| [`algorithms/kotoge2025_evobrain`](algorithms/kotoge2025_evobrain) | Kotoge, R., Chen, Z., Kimura, T., Matsubara, Y., Yanagisawa, T., Kishima, H., & Sakurai, Y. (2025). EvoBrain: Dynamic multi-channel EEG graph modeling for time-evolving brain networks. Advances in Neural Information Processing Systems (NeurIPS 2025). arXiv:2509.15857. | The authors' code and necessary changes to reproduce it | TODO: test and debug reproduction pipeline, ideally test on original TUH dataset, then test on benchmark |
| [`algorithms/hassan2025_mreegwavenet`]() | K. M. Hassan, X. Zhao, H. Sugano and T. Tanaka, "MR-EEGWaveNet: Multiresolutional EEGWaveNet for Seizure Detection from Long EEG Recordings," *APSIPA Transactions on Signal and Information Processing*, vol. 14, no. 1, e32, 2025. doi:[10.1561/116.20250030](http://dx.doi.org/10.1561/116.20250030); arXiv:[2505.17972](https://arxiv.org/abs/2505.17972). | The authors' code and necessary changes to reproduce it | TODO: retrain it on cluster because code doesn't match results on paper|

## Layout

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

## Quick start

```bash
python run.py                                    # list the algorithms
python run.py shou2025_rocket                    # list its stages and options
python run.py shared setup                       # SzCORE's scorer, in its own environment
python run.py shou2025_rocket setup              # the algorithm's environment
python run.py shou2025_rocket reproduce          # the paper's experiment (needs TUSZ: see data/README.md)
python run.py shou2025_rocket szcore-predict --dataset siena --checkpoint models/<model>_<time>_split_<k>.pkl
python run.py shou2025_rocket szcore-score --dataset siena --checkpoint models/<model>_<time>_split_<k>.pkl
```



