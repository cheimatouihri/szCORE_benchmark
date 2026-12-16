# Paper: Wang, Zhao, Luo, Zhou, Li & Pan (Neural Networks 2025)

*EEGMamba: An EEG foundation model with Mamba.* Neural Networks, 192, 107816.
DOI: [10.1016/j.neunet.2025.107816](https://doi.org/10.1016/j.neunet.2025.107816)

EEGMamba is an EEG foundation model based on a bidirectional Mamba encoder. Mamba is a neural network architecture based on structured state space models (SSMs) that is a recent alternative to transformers. We selected this model to evaluate how an EEG foundation model intended for more general use would perform on the specific task of seizure detection. It is fine-tuned on the raw (original, non-BIDS) version of the **CHB-MIT** dataset.

The EEGMamba learning algorithm consists of pre-training and fine-tuning phases. Because the pre-training phase is computationally expensive at five days of training time and Wang et al. publish pre-trained weights, we only replicated the fine-tuning phase using their open-sourced code. Wang et al. conducted self-supervised pre-training via masked autoencoders, using five public EEG datasets, by segmenting EEG signals, randomly masking some segments, and encoding them into embeddings. The embeddings were then fed into the Mamba encoder, composed of a series of forward and backward Mamba blocks. We then followed their fine-tuning methodology by preprocessing the CHB-MIT training dataset, segmenting the EEG recordings in 10-second windows, and running training over 50 epochs using the AdamW optimizer. At inference time, EEGMamba outputs logits. A sigmoid is applied with threshold 0.5 to convert the logit into a binary prediction of seizure/no seizure.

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

Filenames are the modified file copies we used for reproduction.

| Step | What happens | Where |
|---|---|---|
| Data | CHB-MIT dataset (16 bipolar montage channels) for fine-tuning for the downstream seizure-detection task | [not in repo] |
| Preprocessing | Segments data into 10-second windows, fast Fourier transform (FFT)-resampled to 200 Hz, and labels based on annotations. | `preprocessing/preprocessing_for_finetuning/CHB-MIT/process[12]_minmodified.py`, `datasets/chb_dataset_reproducible.py` |
| Model | EEG foundation model built on bidirectional encoder consisting of Mamba (state-space) blocks. Pre-trained and then fine-tuned for seizure detection task. | `finetune_main_deterministic.py` and the model code it imports |
| Validation/Test Splits | CHB-MIT dataset. Code differs from paper. See note below.* | `preprocessing/preprocessing_for_finetuning/CHB-MIT/process2_minmodified.py` |
| Performance Metrics | Accuracy, PR-AUC, ROC-AUC | `finetune_main_deterministic.py` |

*Note on validation/test split discrepancy: The paper (p. 5) states "subjects 1-19 are used for training, 20-21 for validation, and 22-23 for testing." However, the code (original filename in upstream repo: `preprocessing/preprocessing_for_finetuning/CHB-MIT/process2.py`) splits the data as follows: subjects 1-20 are used for training, 21-22 for validation, and 23-24 for testing. Further complicating matters, the [dataset webpage](https://physionet.org/content/chbmit/1.0.0/) notes that `chb01` and `chb21` in the dataset are the same subject, and there is a subject `chb24` that was added later and is not included in the `SUBJECT-INFO` file. Taking all these factors into consideration, there is inherent ambiguity about how the data was split: Did the authors merge subjects `chb01` and `chb21`? (There is no indication in the paper nor code that they did.) Did they include subject `chb24`? (Its inclusion in the code suggests they did.) If they did not merge subjects `chb01` and `chb21` and they did include subject `chb24`, how did they get the total of 23 subjects stated in the paper?

Due to this ambiguity, we decided to follow the code as the approach that is most likely to replicate the author's intentions and process. We left the relevant code to define thetrain/validation/test splits unchanged in `preprocessing/preprocessing_for_finetuning/CHB-MIT/process2_minmodified.py` (lines 33-56). We note that there is a methodological problem with this approach, as it leaks data from the same individual (subject `chb01`/`chb21`) from the training split into the validation split. This is noteworthy when given the highly unique and individualized nature of one's EEG data, which has been likened to a fingerprint or DNA.

## What we changed

| Change | Where | Why |
|---|---|---|
| Pin specific versions for dependencies | `requirements.txt` (in `algorithms/wang2025_eegmamba/`) | Version compatibility errors |
| Use argparse to specify input/output directories | `preprocessing/preprocessing_for_finetuning/CHB-MIT/process1_minmodified.py`, `preprocessing/preprocessing_for_finetuning/CHB-MIT/process2_minmodified.py` | Support dynamic arguments for input/output |
| Increase determinism | `finetune_main_deterministic.py`, `datasets/chb_dataset_reproducible.py`, `models/eegmamba_deterministic.py`, `models/model_for_chb_deterministic.py`, `modules/mamba2_deterministic.py` | Produce deterministic results when code run multiple times with same seed on same hardware to improve reproducibility. See note below* |
| Implement checkpoints | `finetune_main_deterministic.py`, `finetune_trainer_comparison.py` | Allow code to be automatically resumed on RCP |
| Change data loader key name used for Evaluator (line 25) | `finetune_trainer_comparison.py` | Fix typo in original code on which split to use for validation. Promptly fixed by authors in upstream repo after we reported it via GitHub issue. |

*Initial attempts to reliably reproduce the results of this paper were complicated by obtaining highly variable results even from rerunning training multiple times with the same seed, because Mamba depends on fused custom kernels that PyTorch's deterministic-mode setting doesn't cover. This made it difficult to validate the effect of training adjustments such as fine-tuning on different hardware. In an effort to generate a reproducible result for our project, we modified the original code to replace the Triton-based Mamba2 with a pure-PyTorch implementation, enable strict deterministic CUDA and cuBLAS settings, and fix the data order with a sorted file list and a seeded shuffle generator. We repeated multiple training runs with the same seed to verify this had the desired effect of repeatable results on the same hardware.

## How to run

From the repository root (`python run.py wang2025_eegmamba` lists every stage and option):

```bash
python run.py wang2025_eegmamba setup
python run.py wang2025_eegmamba reproduce
python run.py wang2025_eegmamba szcore-predict --dataset seizeit --checkpoint result_model/<name>.pth
python run.py wang2025_eegmamba szcore-score --dataset seizeit --checkpoint result_model/<name>.pth
```

*NOTE: To run fine-tuning with different seeds, the seed needs to be manually updated in `reproduce/run_all_deterministic.sh`.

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