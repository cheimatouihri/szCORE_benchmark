# Use simple CNN baseline model to generate seizure detection predictions for evaluation against SzCORE.


import argparse
import os
import sys

import mne
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'shared'))
import szcore_io
from train import get_cnn  # model definition used for training

BATCH_SIZE = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    """ Parses arguments. """
    parser = argparse.ArgumentParser(
        description="Load a trained CNN and write SzCORE .tsv seizure predictions for a BIDS dataset."
    )
    parser.add_argument("-i", "--in_dir", required=True, help="Path to BIDS dataset root containing the .edf recordings.")
    parser.add_argument("-o", "--out_dir", required=True, help="Path to directory to write the .tsv predictions to.")
    parser.add_argument("-m", "--model", required=True, help="Path to the trained model (.pth) saved by the training script.")
    parser.add_argument("-t", "--threshold", type=float, default=None,
                        help="Logit threshold: segments with logit >= threshold are seizures (default: the one saved with the model).")
    return parser.parse_args()


def load_model(path):
    """ Loads the model saved by the training script. Returns the model and the saved settings. """
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    model = get_cnn()
    model.load_state_dict(bundle["state_dict"])
    return model.to(device).eval(), bundle


def predict_logits(edf, model, channels, fs, segment_s):
    """ Returns segment start times (s), seizure logits and recording info for one .edf file. """
    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
    info = szcore_io.recording_info(raw)  # (duration, start), before any resampling
    if raw.info['sfreq'] != fs:
        raw.resample(fs, verbose=False)
    sig = szcore_io.load_bipolar(raw, channels)  # EEG signals: (16, n_samples), in training order
    win = fs * segment_s
    n = sig.shape[1] // win  # number of segments - full segments only - trailing partial segment is dropped
    if n == 0:
        return np.zeros(0), np.zeros(0), info
    X = sig[:, :n * win].reshape(len(channels), n, win).transpose(1, 0, 2)   # (N, 16, 2560)
    X = np.ascontiguousarray(X, dtype=np.float32)
    logits = []
    with torch.no_grad():
        # iterate over each batch of segments
        for i in range(0, n, BATCH_SIZE):
            batch = torch.from_numpy(X[i:i + BATCH_SIZE]).to(device)
            output = model(batch)  # shape (batch, 1)
            logits.append(output.cpu().numpy()[:, 0])  # one logit per segment - save
    return np.arange(n) * segment_s, np.concatenate(logits), info


def main():
    args = parse_args()
    model, bundle = load_model(args.model)
    # if threshold not specified, default to threshold saved from model training
    threshold = args.threshold if args.threshold is not None else bundle["logit_threshold"]
    print(f"Using logit threshold {threshold:.4f}", flush=True)

    # iterate over each edf file
    for edf, rel in szcore_io.iter_recordings(args.in_dir):
        # make prediction (get logit) for each EEG segment
        starts, logits, info = predict_logits(edf, model, bundle["channels"], bundle["fs"], bundle["segment_s"])
        path = szcore_io.output_path(args.out_dir, rel, None)
        # write predictions to TSV output
        szcore_io.write_tsv(path, starts, (logits >= threshold).astype(int), bundle["segment_s"], info)
        print(rel, flush=True)


if __name__ == '__main__':
    main()