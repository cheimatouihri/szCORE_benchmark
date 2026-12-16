# CNN baseline for seizure detection

A deliberately simple 1D CNN used as a baseline for the SzCORE benchmark: three convolutional layers (kernel size 13, 16→32→64 channels) with ReLU, each of the first two followed by average pooling (factor 4), then global average pooling and a linear output.
We chose 1D convolution to capture the time-series data of EEG as simply as possible. We selected CNN over other simple NN architectures because it is robust to temporal shifts in the input, making it well-suited to handle signals like EEG. We started from the CNN training code and hyperparameters from Lab 8, Exercise 1. We increased the learning rate from 5e-4 to 1e-3 to speed up training and increased the number of epochs from 5 to 10 because training loss was still decreasing after 5. We used kernel size 13 and stride 1 for convolution layers and kernel/stride 4 for average-pooling layers to obtain our targeted receptive field of approximately 1 second. We did not rigorously tune hyperparameters in order to prioritize work on the non-baseline models. The only evaluation performed on the baseline was SzCORE.

The CNN baseline is trained on the BIDS version of the **CHB-MIT** dataset and evaluated on the other SzCORE datasets.

**NOTE:** To train the baseline, the default training data location in the repo is `data/bids/chbmit`. Copy the CHB-MIT BIDS dataset to this location, or run `run.py` with `--chbmit` to pass in a different path to the training data.

## Pipeline

1. **Preprocess** (`preprocess.py`): the CHB-MIT BIDS recordings are
   cut into non-overlapping 10 s segments (16 bipolar channels, 256 Hz, so 16 x 2560 values each).
   A segment is labelled seizure if more than half of it overlaps a seizure. Recordings missing any of the
   16 channels are skipped. Only a fraction of the non-seizure segments is kept (`BACKGROUND_KEEP` in
   `constants.py`) to reduce memory requirements.
2. **Train** (`train.py`): trains the CNN on all CHB-MIT segments and saves `cnn_chbmit.pth`.
3. **Predict** (`szcore/szcore_predict.py`): for each recording of a BIDS dataset, rebuilds the 16 bipolar channels
   from the common-average montage, scores every 10 s segment, and writes a SzCORE events `.tsv`.
4. **Score**: the `.tsv` files are scored with SzCORE's own scorer (event- and sample-based metrics).

```bash
python run.py cnn_baseline setup           # create .venv, install requirements
python run.py cnn_baseline train           # preprocess + train
python run.py cnn_baseline szcore-predict --dataset siena --checkpoint result_model/cnn_chbmit.pth  # generate predictions for the other datasets
python run.py cnn_baseline szcore-score --dataset siena --checkpoint result_model/cnn_chbmit.pth  # score predictions with SzCORE
```

Or call the scripts directly:

```bash
python train.py -i <preprocessed_dir> -o <model_dir>
python szcore/szcore_predict.py -i <bids_dataset> -o <predictions_dir> -m <model_dir>/cnn_chbmit.pth
```

## Model

Simple convolutional neural network based on approach and code from Lab 8.
Input scaling (divide by 100) -> 3 x Conv1d (kernel 13) with average pooling (4) after the
first two -> global average pooling -> linear layer with one output.


## References

- Dan, J., Pale, U., Amirshahi, A., Cappelletti, W., Ingolfsson, T. M., Wang, X., Cossettini, A., Bernini, A., Benini, L., Beniczky, S., Atienza, D., & Ryvlin, P. (2025). SzCORE: Seizure Community Open-Source Research Evaluation framework for the validation of electroencephalography-based automated seizure detection algorithms. Epilepsia, 66(Suppl. 3), 14-24. https://doi.org/10.1111/epi.18113
- Wang, J., Zhao, S., Luo, Z., Zhou, Y., Li, S., & Pan, G. (2025). EEGMamba: An EEG foundation model with Mamba. Neural Networks, 107816. Elsevier.
