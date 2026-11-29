import sys

sys.path.append("../")
from constants_modified import INCLUDED_CHANNELS, FREQUENCY, INCLUDED_CHANNELS_CHB
from data_utils_modified import resampleData, getEDFsignals, getOrderedChannels, getOrderedChannelsCHB
from tqdm import tqdm
import argparse
import numpy as np
import os
import pyedflib
import h5py
import scipy
import time


def read_with_retry(file_name, max_retries=3, retry_delay=1):
    for attempt in range(max_retries):
        try:
            f = pyedflib.EdfReader(file_name)
            return f
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            time.sleep(retry_delay) 
    raise Exception(f"All {max_retries} retries failed.")

def resample_all(raw_edf_dir, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    edf_files = []
    for path, subdirs, files in os.walk(raw_edf_dir):
        for name in files:
            if ".edf" in name:
                edf_files.append(os.path.join(path, name))

    print(f"Found {len(edf_files)} EDF files in {raw_edf_dir}")
    failed_files = []
    for idx in tqdm(range(len(edf_files))):
        edf_fn = edf_files[idx]

        save_fn = os.path.join(save_dir, edf_fn.split("/")[-1].split(".edf")[0] + ".h5")
        if os.path.exists(save_fn):
            continue
        try:
            f = pyedflib.EdfReader(edf_fn)

            # TODO change which version to run for TUH vs CHB-MIT
            # orderedChannels = getOrderedChannels(
            #     edf_fn, False, f.getSignalLabels(),
            #     [c.replace("EEG ", "") for c in INCLUDED_CHANNELS]
            # )
            orderedChannels = getOrderedChannelsCHB(
                edf_fn, False, f.getSignalLabels(), INCLUDED_CHANNELS_CHB
            )
            signals = getEDFsignals(f)
            signal_array = np.array(signals[orderedChannels, :])
            sample_freq = f.getSampleFrequency(0)
            if sample_freq != FREQUENCY:
                signal_array = resampleData(
                    signal_array,
                    to_freq=FREQUENCY,
                    window_size=int(signal_array.shape[1] / sample_freq),
                )

            with h5py.File(save_fn, "w") as hf:
                hf.create_dataset("resampled_signal", data=signal_array)
                hf.create_dataset("resample_freq", data=FREQUENCY)

        except BaseException as e:
            print(f"An error occurred: {e}")  
            print(f"Failed to process {edf_fn}")
            failed_files.append(edf_fn)

    print("DONE with resampling. {} files failed.".format(len(failed_files)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Resample.")
    parser.add_argument(
        "--raw_edf_dir",
        type=str,
        default=None,
        help="Full path to raw edf files.",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Full path to dir to save resampled signals.",
    )
    args = parser.parse_args()

    resample_all(args.raw_edf_dir, args.save_dir)
