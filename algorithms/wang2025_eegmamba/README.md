# Paper: Wang, Zhao, Luo, Zhou, Li & Pan (Neural Networks 2025)

*EEGMamba: An EEG foundation model with Mamba.* Neural Networks, 192, 107816.
DOI: [10.1016/j.neunet.2025.107816](https://doi.org/10.1016/j.neunet.2025.107816)

The authors published their code ([wjq-learning/EEGMamba](https://github.com/wjq-learning/EEGMamba), MIT) and [pre-trained weights](https://huggingface.co/weighting666/EEGMamba/tree/main). This is a **reproduction of their code**;
every change we made to it is detailed in [What we changed](#what-we-changed).

## What is in this folder

| Item | What it is |
|---|---|
| `stages.toml` | The list of stages. Each has a name and the shell command it runs; `[defaults]` gives the values of its options. `python run.py wang2025_eegmamba <name>` runs one |
| `requirements.txt` | The packages EEGMamba needs, plus SzCORE's `epilepsy2bids` |
| `upstream/` | The authors' code, with only the modifications needed to run it as part of our pipeline |
| `reproduce/` | Ours: `run_all.sh` runs preprocessing and then finetuning |

## The paper's method, as the code runs it

| Step | What happens | Where |
|---|---|---|
| Data | CHB-MIT dataset (16 bipolar montage channels) for fine-tuning for the downstream seizure-detection task | [not in repo] |
| Windows | 10 seconds at 256 Hz | `process2_modified.py` |
| Model | EEG foundation model built on Mamba (state-space) blocks, with a spatio-temporal-adaptive module for variable channel counts and lengths, and a task-aware mixture of experts for multi-task use. Pretrained and then fine-tuned for seizure detection task. | `finetune_main.py` and the model code it imports |
| Validation | CHB-MIT dataset: subjects 1-19 used for training, 20-21 for validation, and 22-23 for testing | `process2_modified.py` |
| Performance Metrics | Accuracy, PR-AUC, ROC-AUC | `finetune_main.py` |

## What we changed

| Change | Where | Why |
|---|---|---|
| Python version | N/A | Availability on compute cluster used for testing | 
| Enforce maximum versions for some dependencies | `requirements.txt` | Version compatibility errors |
| Initial data loader | `process1_replacement_bids.py` | Support starting from BIDS-compatible dataset format |
| Use argparse to specify input/output directories | `process2_modified.py` | Support dynamic arguments for input/output |
| Implement checkpoints | `finetune_main_deterministic.py` | Allow code to be automatically resumed on RCP |

## How to run

From the repository root (`python run.py wang2025_eegmamba` lists every stage and option):

```bash
python run.py wang2025_eegmamba setup
python run.py wang2025_eegmamba reproduce
```

## References
```bibtex
@article{wang2025eegmamba,
    title={EEGMamba: An EEG foundation model with Mamba},
    author={Wang, Jiquan and Zhao, Sha and Luo, Zhiling and Zhou, Yangxuan and Li, Shijian and Pan, Gang},
    journal={Neural Networks},
    pages={107816},
    year={2025},
    publisher={Elsevier}
}

@inproceedings{wang2025cbramod,
    title={{CB}raMod: A Criss-Cross Brain Foundation Model for {EEG} Decoding},
    author={Jiquan Wang and Sha Zhao and Zhiling Luo and Yangxuan Zhou and Haiteng Jiang and Shijian Li and Tao Li and Gang Pan},
    booktitle={The Thirteenth International Conference on Learning Representations},
    year={2025},
    url={https://openreview.net/forum?id=NPNUHgHF2w}
}
```