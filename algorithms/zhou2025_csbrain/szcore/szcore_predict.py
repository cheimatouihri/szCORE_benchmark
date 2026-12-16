"""SzCORE predictions for CSBrain fine-tuned on CHB-MIT: one events TSV per recording of a BIDS dataset.
usage: python szcore/szcore_predict.py <bids_dataset> <out_dir> <model.pth> [threshold(s), default 0.5]
       (normally via `python run.py zhou2025_csbrain szcore-predict --dataset <name>`)
env SHARD=k/n (optional): process only recordings k, k+n, ... so n jobs can split a dataset; outputs identical.
"""
import glob
import os
import sys
from argparse import Namespace

import mne
import numpy as np
import torch
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'upstream'))                 # CSBrain authors' code @ 185aee5
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'shared'))       # <repo>/shared/szcore_utils.py
from szcore_utils import iter_recordings, load_bipolar, output_path, recording_info, write_tsv  # noqa: E402

# Training channels in training order (CBraMod process2.py `channels`, model_for_chb.py `chbmit_electrode_labels`)
TRAIN_NAMES = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
               'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2']
FS = 256                  # Hz, SzCORE BIDS rate (= CHB-MIT's)
WINDOW_S = 10             # s, back-to-back windows as in training
MODEL_SAMPLES = 2000      # samples per window after resampling (200 Hz)
SCALE = 100.0
BATCH_SIZE = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Datasets the model was trained on are not scored
# tuh is still run but must be flagged: TUSZ is part of the TUEG pretraining corpus
TRAINED_ON = {'chbmit'}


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


def run_dataset(root, out, model, thresholds):
    k, n = map(int, os.environ.get('SHARD', '0/1').split('/'))   # SHARD=k/n: only every n-th recording, from k
    for i, (edf, rel) in enumerate(iter_recordings(root)):
        if i % n != k:                                      # another job (shard) handles it; outputs are the same
            continue
        paths = [output_path(out, rel, t if len(thresholds) > 1 else None) for t in thresholds]
        if all(os.path.exists(p) for p in paths):          # done by an earlier, stopped run
            continue
        raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
        info = recording_info(raw)                         # duration and start, read before any resampling
        starts, probs = predict_probs(raw, model)
        npz = os.path.join(out.rstrip('/') + '_probs', rel.replace('_events.tsv', '.npz'))   # outside the TSV tree
        os.makedirs(os.path.dirname(npz), exist_ok=True)
        np.savez(npz, starts=starts, probs=probs, duration=info[0])
        for t, path in zip(thresholds, paths):
            write_tsv(path, starts, (probs > t).astype(int), WINDOW_S, info)
        print(rel, flush=True)


if __name__ == '__main__':
    root, out, model = sys.argv[1].rstrip('/'), sys.argv[2], load_model(sys.argv[3])
    thresholds = [float(t) for t in (sys.argv[4] if len(sys.argv) > 4 else '0.5').split(',')]
    if glob.glob(os.path.join(root, 'sub-*')):           
        run_dataset(root, out, model, thresholds)
    else:                                                
        for d in sorted(os.listdir(root)):
            if not glob.glob(os.path.join(root, d, 'sub-*')):
                continue
            if d in TRAINED_ON:
                print(f'skip {d} (training data)', flush=True)
                continue
            print(f'=== {d} ===', flush=True)
            run_dataset(os.path.join(root, d), os.path.join(out, d), model, thresholds)