# Runs a CSBrain checkpoint fine-tuned on CHB-MIT (.pth, bare state_dict, saved by upstream/finetune_trainer.py)
# over every recording of a SzCORE BIDS dataset and writes one events TSV per recording, for szcore-evaluation.
# usage: python szcore/szcore_predict.py <bids_root> <out_dir> <model.pth> [thresholds, e.g. 0.3,0.5,0.7]
# With several thresholds the model runs once per recording and TSVs go to <out_dir>/thr_<t>/.
# Every window's probability is also saved to <out_dir>_probs/<recording>.npz, so thresholds or smoothing can be
# studied later without running the model again.
#
# Preprocessing replicates the authors' CHB-MIT pipeline (CBraMod preprocessing/CHB-MIT/process1+process2, then
# upstream/datasets/chb_dataset.py): 16 bipolar channels in microvolts -> back-to-back 10 s segments at 256 Hz ->
# scipy.signal.resample to 2000 samples (200 Hz) -> reshape (16, 10, 200) -> divide by 100. No filtering.
# Reading channels and writing TSVs use the team's shared/szcore_io.py.
import os
import sys
from argparse import Namespace

import mne
import numpy as np
import torch
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'upstream'))                 # CSBrain authors' code @ 185aee5
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'shared'))       # <repo>/shared/szcore_io.py
from szcore_io import iter_recordings, load_bipolar, output_path, recording_info, write_tsv  # noqa: E402

# Training channels in training order (CBraMod process2.py `channels`, model_for_chb.py `chbmit_electrode_labels`)
TRAIN_NAMES = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
               'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2']
FS = 256                  # Hz, SzCORE BIDS rate (= CHB-MIT's)
WINDOW_S = 10             # s, back-to-back windows as in training
MODEL_SAMPLES = 2000      # samples per window after resampling (200 Hz)
SCALE = 100.0
BATCH_SIZE = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(path):
    from models import model_for_chb                                       # upstream
    params = Namespace(model='CSBrain', n_layer=12, dropout=0.1, cuda=0,
                       use_pretrained_weights=False)  # the fine-tuned state_dict already holds the backbone
    model = model_for_chb.Model(params)
    state = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict({k.replace('module.', '', 1): v for k, v in state.items()}, strict=True)
    return model.to(DEVICE).eval()


def predict_probs(raw, model):
    """Window start times (s) and seizure probabilities for one recording."""
    if raw.info['sfreq'] != FS:
        raw.resample(FS, verbose=False)
    sig = load_bipolar(raw, TRAIN_NAMES)                  # (16, n) in uV, rebuilt from the common-average channels
    n = sig.shape[1] // (FS * WINDOW_S)                   # full windows only, as in training
    if n == 0:
        return np.zeros(0), np.zeros(0)
    X = sig[:, :n * FS * WINDOW_S].reshape(16, n, FS * WINDOW_S).transpose(1, 0, 2)   # (N, 16, 2560)
    X = signal.resample(X, MODEL_SAMPLES, axis=2)                                     # FFT resample, as chb_dataset.py
    X = (X.reshape(n, 16, WINDOW_S, 200) / SCALE).astype(np.float32)                  # (N, 16, 10 patches, 200)
    probs = []
    with torch.no_grad():
        for i in range(0, n, BATCH_SIZE):
            probs.append(torch.sigmoid(model(torch.from_numpy(X[i:i + BATCH_SIZE]).to(DEVICE))).cpu().numpy())
    return np.arange(n) * WINDOW_S, np.concatenate(probs)


if __name__ == '__main__':
    root, out, model = sys.argv[1], sys.argv[2], load_model(sys.argv[3])
    thresholds = [float(t) for t in (sys.argv[4] if len(sys.argv) > 4 else '0.5').split(',')]
    for edf, rel in iter_recordings(root):
        raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
        info = recording_info(raw)                         # duration and start, read before any resampling
        starts, probs = predict_probs(raw, model)
        npz = os.path.join(out.rstrip('/') + '_probs', rel.replace('_events.tsv', '.npz'))   # outside the TSV tree
        os.makedirs(os.path.dirname(npz), exist_ok=True)
        np.savez(npz, starts=starts, probs=probs, duration=info[0])
        for t in thresholds:
            path = output_path(out, rel, t if len(thresholds) > 1 else None)
            write_tsv(path, starts, (probs > t).astype(int), WINDOW_S, info)
        print(rel, flush=True)