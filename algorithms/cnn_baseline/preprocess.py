from pyedflib import highlevel
import os
import glob
import argparse
import pandas as pd
import pickle
import numpy as np
from constants import *


rng = np.random.default_rng(0)


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Preprocess seizure dataset in BIDS-compatible format: cut into labelled 10 s segments. "
        "Outputs one .pkl file per segment ({'X': (16, 2560) array, 'y': 0/1}).")
    )
    parser.add_argument("-i", "--in_dir", required=True, help="Path to BIDS directory containing sub-* folders.")
    parser.add_argument("-o", "--out_dir", required=True, help="Path to directory to write output to.")
    args = parser.parse_args()
    return args


def preproc_edf(edf_file, out_dir):
    # read EDF files
    signals, signal_headers, _ = highlevel.read_edf(edf_file)
    # create mapping of channel names to signals
    channel_mapping = {}
    for signal, header in zip(signals, signal_headers):
        channel_name = header["label"].strip().upper()
        channel_mapping.setdefault(channel_name, signal)  # keep first if a channel is duplicated

    # skip recordings that don't have all 16 channels
    if not all(ch in channel_mapping for ch in CHANNELS):
        print(f"Skipping {edf_file}: missing channels")
        return
    data = np.stack([channel_mapping[ch] for ch in CHANNELS]).astype(np.float32)  # (16, T)

    # read seizure onsets/durations from events.tsv
    events_file = edf_file.replace("_eeg.edf", "_events.tsv")
    events = pd.read_csv(events_file, sep='\t')
    # keep only events where seizure occurred
    sz = events[events["eventType"].str.contains("sz", na=False)]
    # record all seizure start/end times (in samples)
    times = []
    for row in sz.itertuples():
        start_sample = int(row.onset * FREQ)
        end_sample = int((row.onset + row.duration) * FREQ)
        times.append((start_sample, end_sample))

    # cut into non-overlapping 10 s segments, label 1 if more than half is seizure
    os.makedirs(out_dir, exist_ok=True)
    out_name = os.path.basename(edf_file).replace("_eeg.edf", "")
    for i in range(0, data.shape[1] - WIN + 1, WIN):
        overlap = sum(max(0, min(end, i + WIN) - max(start, i)) for start, end in times)
        label = int(overlap > WIN / 2)
        if label == 0 and rng.random() > BACKGROUND_KEEP:
            continue
        with open(os.path.join(out_dir, f"{out_name}-{i}.pkl"), "wb") as fh:
            pickle.dump({"X": data[:, i:i + WIN], "y": label}, fh)


def main():
    # parse input args
    args = parse_args()
    in_dir = args.in_dir
    out_dir = args.out_dir

    subjects = sorted(glob.glob(os.path.join(in_dir, "sub-*")))
    for subj in subjects:
        edfs = sorted(glob.glob(os.path.join(subj, "ses-*", "eeg", "*.edf")))
        for edf in edfs:
            preproc_edf(edf, out_dir)


if __name__ == "__main__":
    main()