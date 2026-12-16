import os
import sys
import argparse
import h5py
from tqdm import tqdm
from dataloader_detection_modified import computeSliceMatrix
import pickle
import numpy as np


# Note: Small bugfix: Had to add data/ to path:
FILE_MARKER_DIR = "./data/file_markers_detection_modified"


def main(
        resample_dir,
        raw_data_dir,
        output_dir,
        clip_len,
        time_step_size,
        is_fft=True):
    type = ""
    with open(os.path.join(
            FILE_MARKER_DIR, type + "trainSet_seq2seq_" + str(clip_len) + "s_sz.txt"), "r") as f:
        train_str = f.readlines()
    train_tuples = [curr_str.strip('\n').split(',') for curr_str in train_str]
    with open(os.path.join(
            FILE_MARKER_DIR, type + "trainSet_seq2seq_" + str(clip_len) + "s_nosz.txt"), "r") as f:
        train_str = f.readlines()
    train_tuples = train_tuples + \
        [curr_str.strip('\n').split(',') for curr_str in train_str]

    with open(os.path.join(
            FILE_MARKER_DIR, type + "devSet_seq2seq_" + str(clip_len) + "s_sz.txt"), "r") as f:
        dev_str = f.readlines()
    dev_tuples = [curr_str.strip('\n').split(',') for curr_str in dev_str]
    with open(os.path.join(
            FILE_MARKER_DIR, type + "devSet_seq2seq_" + str(clip_len) + "s_nosz.txt"), "r") as f:
        dev_str = f.readlines()
    dev_tuples = dev_tuples + \
        [curr_str.strip('\n').split(',') for curr_str in dev_str]

    with open(os.path.join(
            FILE_MARKER_DIR, type + "testSet_seq2seq_" + str(clip_len) + "s_sz.txt"), "r") as f:
        test_str = f.readlines()
    test_tuples = [curr_str.strip('\n').split(',') for curr_str in test_str]
    with open(os.path.join(
            FILE_MARKER_DIR, type + "testSet_seq2seq_" + str(clip_len) + "s_nosz.txt"), "r") as f:
        test_str = f.readlines()
    test_tuples = test_tuples + \
        [curr_str.strip('\n').split(',') for curr_str in test_str]

    all_tuples = train_tuples + dev_tuples + test_tuples

    edf_paths = {}
    for path, subdirs, files in os.walk(raw_data_dir):
        for name in files:
            if name.endswith(".edf"):
                edf_paths[name[:-4]] = os.path.join(path, name)

    output_dir = os.path.join(
        output_dir,
        'clipLen' +
        str(clip_len) +
        '_timeStepSize' +
        str(time_step_size))
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    n_train = len(train_tuples)
    ch_sum, ch_sqsum, count = 0.0, 0.0, 0
    for idx in tqdm(range(len(all_tuples))):
        h5_fn, _ = all_tuples[idx]
        edf_fn = h5_fn.split('.edf')[0] + '.edf'
        edf_fn_full = edf_paths[h5_fn.split('.edf')[0]]
        clip_idx = int(h5_fn.split('_')[-1].split('.h5')[0])
        h5_fn = h5_fn.split('.edf')[0] + '.h5'

        eeg_clip, _ = computeSliceMatrix(
            h5_fn=os.path.join(resample_dir, h5_fn),
            edf_fn=edf_fn_full,
            clip_idx=clip_idx,
            time_step_size=time_step_size,
            clip_len=clip_len,
            is_fft=is_fft)

        if idx < n_train:
            x = eeg_clip.astype(np.float64)
            ch_sum = ch_sum + x.sum(axis=(0, 2))
            ch_sqsum = ch_sqsum + (x ** 2).sum(axis=(0, 2))
            count += x.shape[0] * x.shape[2]

        with h5py.File(os.path.join(output_dir, edf_fn + '_' + str(clip_idx) + '.h5'), 'w') as hf:
            hf.create_dataset('clip', data=eeg_clip)

    # z-normalize data
    mean = ch_sum / count
    std = np.sqrt(ch_sqsum / count - mean ** 2)
    mean, std = mean.reshape(1, -1, 1), std.reshape(1, -1, 1)   # (1, channels, 1)
    for name, arr in [("means", mean), ("stds", std)]:
        fn = os.path.join(FILE_MARKER_DIR,
                        f"{name}_seq2seq_fft_{clip_len}s_szdetect_single.pkl")
        with open(fn, "wb") as f:
            pickle.dump(arr, f)
    print("mean/std shape:", mean.shape)

    print("Preprocessing DONE.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--resampled_dir",
        type=str,
        default=None,
        help="Directory to resampled signals.")
    parser.add_argument(
        "--raw_data_dir",
        type=str,
        default=None,
        help="Directory to raw edf files.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory.")
    parser.add_argument(
        "--clip_len",
        type=int,
        default=60,
        help="EEG clip length in seconds.")
    parser.add_argument(
        "--time_step_size",
        type=int,
        default=1,
        help="Time step size in seconds.")
    parser.add_argument(
        "--is_fft",
        action="store_true",
        default=False,
        help="Whether to perform FFT.")

    args = parser.parse_args()
    main(
        args.resampled_dir,
        args.raw_data_dir,
        args.output_dir,
        args.clip_len,
        args.time_step_size,
        args.is_fft)
