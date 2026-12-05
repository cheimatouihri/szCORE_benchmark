# Runs a fine-tuned EEGMamba checkpoint (.pth, bare state_dict) over every recording of a SzCORE BIDS dataset
# and writes one events TSV per recording, for szcore-evaluation.
# usage: python szcore_predict_eegmamba.py <bids_root> <out_dir> <model.pth> [thresholds, e.g. 0.3,0.5,0.7]
# With several thresholds the model runs once per recording and TSVs go to <out_dir>/thr_<t>/.
#
# Preprocessing replicates the authors' CHB-MIT pipeline (process1/process2 + datasets/chb_dataset*.py):
#   16 bipolar channels (physical units, uV) -> back-to-back 10 s segments at 256 Hz -> scipy.signal.resample to
#   2000 samples (200 Hz) -> reshape (16, 10, 200) -> divide by 100. No filtering is applied in the authors' pipeline.
import sys, os, glob
from argparse import Namespace
import numpy as np, mne, torch
from scipy import signal
from epilepsy2bids.annotations import Annotations

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'upstream', 'EEGMamba'))  # the authors' modules (models, utils)

# Training channels in training order: FP1-F7 F7-T7 T7-P7 P7-O1 FP2-F8 F8-T8 T8-P8 P8-O2
#                                      FP1-F3 F3-C3 C3-P3 P3-O1 FP2-F4 F4-C4 C4-P4 P4-O2
TRAIN_NAMES = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
               'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2']
BIPOLAR_PAIRS = [tuple(n.split('-')) for n in TRAIN_NAMES]
# Files may use the old 10-20 names (T3/T4/T5/T6) or the new ones (T7/T8/P7/P8); everything is mapped to the new
# ones, as in the training preprocessing (process2).
ALIASES = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}


def norm_channel_name(name):
    return '-'.join(ALIASES.get(p, p) for p in name.upper().split('-'))

FS = 256          # Hz, recording rate (benchmark guarantees 256 Hz)
WINDOW_S = 10     # s; non-overlapping, so no stride (training segments are 10 s back-to-back)
MODEL_FS_SAMPLES = 2000   # samples per window after resampling (= 200 Hz)
SCALE = 100.0

MODEL_MODULE = 'models.model_for_chb_deterministic'
BATCH_SIZE = 64
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(path):
    import importlib
    # Model.__init__ reads only these: classifier, dropout, use_pretrained_weights (cuda/foundation_dir only if True)
    params = Namespace(dropout=0.1, classifier='all_patch_reps',  # must equal the training args
                       use_pretrained_weights=False)  # the fine-tuned state_dict already contains the backbone
    model = importlib.import_module(MODEL_MODULE).Model(params)
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {k.replace('module.', '', 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


def bipolar_uv(raw):
    """(16, n_samples) bipolar signals in microvolts, in training order."""
    if raw.info['sfreq'] != FS:
        raw.resample(FS, verbose=False)
    bip = {norm_channel_name(c): c for c in raw.ch_names}
    if all(n in bip for n in TRAIN_NAMES):  # file already holds the CHB-MIT bipolar channels
        return raw.copy().pick([bip[n] for n in TRAIN_NAMES]).reorder_channels([bip[n] for n in TRAIN_NAMES]).get_data() * 1e6
    names = {norm_channel_name(c.upper().replace('-AVG', '')): c for c in raw.ch_names}  # referential, e.g. Fp1-Avg
    idx ={c: i for i, c in enumerate(dict.fromkeys(c for pair in BIPOLAR_PAIRS for c in pair))}
    order = [names[c] for c in idx]
    data = raw.copy().pick(order).reorder_channels(order).get_data()
    # difference of two common-average channels equals the bipolar difference; MNE gives volts, training used uV
    return np.stack([data[idx[a]] - data[idx[b]] for a, b in BIPOLAR_PAIRS]) * 1e6


def predict_probs(edf, model):
    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
    duration, start = raw.n_times / raw.info['sfreq'], raw.info['meas_date']
    sig = bipolar_uv(raw)
    n = sig.shape[1] // (FS * WINDOW_S)      # full windows only, as in training; a trailing partial window is dropped
    if n == 0:
        return np.zeros(0), np.zeros(0), duration, start
    X = sig[:, :n * FS * WINDOW_S].reshape(16, n, FS * WINDOW_S).transpose(1, 0, 2)   # (N, 16, 2560)
    X = signal.resample(X, MODEL_FS_SAMPLES, axis=2)                                  # FFT resample, as in training
    X = (X.reshape(n, 16, WINDOW_S, 200) / SCALE).astype(np.float32)                  # (N, 16, 10 patches, 200)
    probs = []
    with torch.no_grad():
        for i in range(0, n, BATCH_SIZE):
            out = model(torch.from_numpy(X[i:i + BATCH_SIZE]).to(DEVICE))
            probs.append(torch.sigmoid(out).cpu().numpy())  # model returns one logit per window, shape (B,)
    return np.arange(n) * WINDOW_S, np.concatenate(probs), duration, start


def write_tsv(path, starts, y, duration, start):
    events = []
    for t in starts[y == 1]:  # touching seizure windows become one event
        if events and events[-1][1] >= t:
            events[-1][1] = t + WINDOW_S
        else:
            events.append([t, t + WINDOW_S])
    annotations = Annotations.loadEvents(events, duration)  # a bckg row if no events
    for a in annotations.events:
        a['dateTime'] = start or 'n/a'
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    annotations.saveTsv(path)


if __name__ == '__main__':
    root, out, model = sys.argv[1], sys.argv[2], load_model(sys.argv[3])
    thresholds = [float(t) for t in (sys.argv[4] if len(sys.argv) > 4 else '0.5').split(',')]
    for edf in sorted(glob.glob(f'{root}/sub-*/ses-*/eeg/*_eeg.edf')):
        starts, probs, duration, start = predict_probs(edf, model)
        rel = os.path.relpath(edf, root).replace('_eeg.edf', '_events.tsv')  # layout szcore_evaluation expects
        for t in thresholds:
            folder = out if len(thresholds) == 1 else os.path.join(out, f'thr_{t}')
            write_tsv(os.path.join(folder, rel), starts, (probs > t).astype(int), duration, start)
        print(rel)