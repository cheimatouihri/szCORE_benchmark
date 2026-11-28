# SzCORE reimplementations

Seizure-detection algorithms from published papers, reproduced the way their authors ran them, then tested on the
[SzCORE benchmark](https://epilepsybenchmarks.com/benchmark/). Each algorithm has its own folder with its own
environment; one command runs any stage of any of them.

## Algorithms

| Folder | Paper | Code | Status |
|---|---|---|---|
| [`algorithms/shou2025_rocket`](algorithms/shou2025_rocket) | Shou, Fransén & Uribarri, *Computationally Efficient and Generalizable Machine Learning Algorithms for Seizure Detection from EEG Signals*, NeurIPS 2025 TS4H workshop | The authors' code and neccessary changes to reproduce it | TODO: actually reproduce using full tusz data, then test on benchmark |

## Layout

```
README.md         this page
run.py            one command for every algorithm: python run.py <algorithm> <stage>
data/             the datasets, shared by all algorithms (not in git; see data/README.md)
shared/           SzCORE's scorer environment, used by every algorithm
algorithms/
  <paper>/        one folder per paper:
    README.md         the paper's method, what we changed and why, what changed for SzCORE, how to run
    stages.toml       the stages: each a name and the shell command run.py runs for it
    requirements.txt  the algorithm's Python packages
    config.yaml       the paper's settings, used for every run we report
    upstream/         the authors' code (when published), with our fixes as separate commits
    reproduce/        runs the paper's experiment and builds its tables
    szcore/           runs a trained model over a SzCORE dataset, for SzCORE's scorer
    experiments/      our experiments beyond the paper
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

`run.py` needs only Python 3.11+. Every stage prints the exact command it runs, from the algorithm's folder, in the
algorithm's environment.


