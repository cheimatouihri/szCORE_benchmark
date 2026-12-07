import argparse
import os
import sys

import joblib
import mne
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'shared'))  # adjust to where szcore_io lives
import szcore_io


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load a trained logistic regression model and write SzCORE .tsv seizure predictions for a BIDS dataset."
    )
    parser.add_argument("-i", "--in_dir", required=True, help="Path to BIDS dataset root containing the .edf recordings.")
    parser.add_argument("-o", "--out_dir", required=True, help="Path to directory to write the .tsv predictions to.")
    parser.add_argument("-m", "--model", required=True, help="Path to the trained model (.joblib) saved by the training script.")
    parser.add_argument("-t", "--threshold", type=float, default=0.5,
                        help="Seizure probability threshold: windows with probability > threshold are seizures (default: 0.5).")
    return parser.parse_args()


def load_model(path):
    """ Loads the model bundle saved by the training script. """
    bundle = joblib.load(path)
    return bundle["model"], bundle["channels"], bundle["fs"], bundle["window_s"]


def predict_probs(edf, model, channels, fs, window_s):
    """ Returns window start times (s), seizure probabilities and recording info for one .edf file. """
    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
    info = szcore_io.recording_info(raw)               # (duration, start), taken before any resampling
    if raw.info['sfreq'] != fs:
        raw.resample(fs, verbose=False)
    sig = szcore_io.load_bipolar(raw, channels)        # (n_channels, n_samples) in uV, training order
    win = fs * window_s
    n = sig.shape[1] // win                            # full windows only, as in training; a trailing partial window is dropped
    if n == 0:
        return np.zeros(0), np.zeros(0), info
    X = sig[:, :n * win].reshape(len(channels), n, win).transpose(1, 0, 2)   # (N, 16, 2560)
    X = X.reshape(n, -1).astype(np.float32)                                  # flatten each window like in training
    probs = model.predict_proba(X)[:, 1]               # the pipeline applies the saved StandardScaler
    return np.arange(n) * window_s, probs, info


def main():
    args = parse_args()
    model, channels, fs, window_s = load_model(args.model)

    for edf, rel in szcore_io.iter_recordings(args.in_dir):
        starts, probs, info = predict_probs(edf, model, channels, fs, window_s)
        path = szcore_io.output_path(args.out_dir, rel, None)
        szcore_io.write_tsv(path, starts, (probs > args.threshold).astype(int), window_s, info)
        print(rel)


if __name__ == '__main__':
    main()