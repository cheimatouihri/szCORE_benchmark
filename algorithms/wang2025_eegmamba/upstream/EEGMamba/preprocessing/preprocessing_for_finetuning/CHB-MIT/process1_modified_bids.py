from pyedflib import highlevel
import os
import glob
import argparse
import pandas as pd
import pickle


CHANNELS = [
    "FP1-F7",
    "F7-T7",
    "T7-P7",
    "P7-O1",
    "FP2-F8",
    "F8-T8",
    "T8-P8",
    "P8-O2",
    "FP1-F3",
    "F3-C3",
    "C3-P3",
    "P3-O1",
    "FP2-F4",
    "F4-C4",
    "C4-P4",
    "P4-O2",
]
FREQ = 256


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Preprocess seizure dataset in BIDS-compatible format: get seizure start/end times. " 
        "Outputs one .pkl file per EEG recording.")
    )
    parser.add_argument("-i", "--in_dir", required=True, help="Path to directory with input BIDS-format EEG data.")
    parser.add_argument("-o", "--out_dir", required=True, help="Path to directory to write output to.")
    args = parser.parse_args()
    return args


def preproc_edf(edf_file, out_dir):
    # read EDF files
    signals, signal_headers, _ = highlevel.read_edf(edf_file)
    # create mapping of channel names to signals
    channel_mapping = {}
    for signal, header in zip(signals, signal_headers):
        channel_name = header["label"]
        channel_mapping[channel_name] = signal

    # read seizure onsets/durations from events.tsv
    events_file = edf_file.replace("_eeg.edf", "_events.tsv")
    events = pd.read_csv(events_file, sep='\t')
    event_types = events["eventType"]
    # keep only events where seizure occurred
    is_seizure = event_types.str.contains("sz")
    sz = events[is_seizure]
    # record all seizure start/end times based on data from events.tsv
    times = []
    for row in sz.itertuples():
        start_sample = int(row.onset * FREQ)
        end_sample = int((row.onset + row.duration) * FREQ)
        times.append((start_sample, end_sample))

    channel_mapping["metadata"] = {"times": times}

    # output pkl files in the format the EEGMamba pipeline expects
    os.makedirs(out_dir, exist_ok=True)
    out_name = edf_file.split('/')[-1].replace("_eeg.edf", "")
    out_filepath = os.path.join(out_dir, out_name)
    pickle.dump(channel_mapping, open(out_filepath, "wb"))


def main():
    # parse input args
    args = parse_args()
    data_dir = args.in_dir
    out_dir = args.out_dir

    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    subjects = sorted(glob.glob(os.path.join(data_dir, "sub-*")))
    for subj in subjects:
        edfs = sorted(glob.glob(os.path.join(subj, "ses-*", "eeg", "*.edf")))
        subj_id = subj.split('/')[-1].split('-')[1]
        subj_out_dir = os.path.join(out_dir, f"chb{subj_id}")
        for edf in edfs:
            preproc_edf(edf, subj_out_dir)


if __name__ == "__main__":
    main()