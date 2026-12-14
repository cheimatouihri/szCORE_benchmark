# Runs a model over every recording of a SzCORE dataset 
# and writes one events TSV per recording, for SzCORE's scorer. Windows and predictions as in evaluate.py's
# evaluate_recording: polyphase resampling to 128 Hz, back-to-back 8 s windows, model.predict; touching seizure windows
# become one event, written with epilepsy2bids.
# usage: python szcore/szcore_predict.py <bids_root> <out_dir> <model.pkl>
import sys, os, io, glob
import numpy as np, mne, joblib, torch
from sklearn.svm import SVC
from epilepsy2bids.annotations import Annotations

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'upstream'))  # the authors' modules

CHANNELS = ['FP1', 'F3', 'C3', 'P3', 'O1', 'F7', 'T3', 'T5', 'FZ', 'CZ', 'PZ', 'FP2', 'F4', 'C4', 'P4', 'O2', 'F8', 'T4', 'T6']  # training order
EPOCH = 8  # s, config.yaml's epoch_duration

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # the GPU when the job has one
# a model trained on a GPU holds CUDA tensors: load them onto the CPU first
torch.storage._load_from_bytes = lambda b: torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)


def load_model(path):
    model = joblib.load(path)
    for m in getattr(model, 'derockets', [model]):  # each Detach-ROCKET of an ensemble, or the model itself
        if hasattr(getattr(m, '_full_transformer', None), 'device'):
            m._full_transformer.device = DEVICE
            m._full_transformer.to(DEVICE)
    return model


def predict_windows(edf, model):
    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
    duration, start = raw.n_times / raw.info['sfreq'], raw.info['meas_date']
    names = {c.upper().replace('-AVG', ''): c for c in raw.ch_names}
    names |= {old: names[new] for old, new in [('T3', 'T7'), ('T4', 'T8'), ('T5', 'P7'), ('T6', 'P8')] if new in names and old not in names}  # newer 10-20 names
    raw.pick([names[c] for c in CHANNELS]).reorder_channels([names[c] for c in CHANNELS])  # extra channels are ignored
    raw.resample(128, method='polyphase', verbose=False)  # the training rate (half of SzCORE's 256 Hz)
    if raw._last_time < EPOCH:
        return np.zeros(0), np.zeros(0, int), duration, start
    e = mne.make_fixed_length_epochs(raw, duration=EPOCH, overlap=0, verbose=False)
    X = e.get_data(verbose=False).astype(np.float32)
    if isinstance(model, SVC):  # STFT + SVM
        from FFT import generate_psd_feature
        X = generate_psd_feature(X, EPOCH, int(raw.info['sfreq']))
    return e.events[:, 0] / raw.info['sfreq'], np.asarray(model.predict(X)).astype(int), duration, start


def write_tsv(path, starts, y, duration, start):
    events = []
    for t in starts[y == 1]:  # touching seizure windows become one event
        if events and events[-1][1] >= t:
            events[-1][1] = t + EPOCH
        else:
            events.append([t, t + EPOCH])
    annotations = Annotations.loadEvents(events, duration)  # SzCORE's TSV format (epilepsy2bids); a bckg row if no events
    for a in annotations.events:
        a['dateTime'] = start or 'n/a'  # recording start, as in the dataset's own events.tsv
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    annotations.saveTsv(path + '.tmp')
    os.replace(path + '.tmp', path)  # whole files only, so a stopped run never leaves a half-written TSV


if __name__ == '__main__':
    root, out, model = sys.argv[1], sys.argv[2], load_model(sys.argv[3])
    for edf in sorted(glob.glob(f'{root}/sub-*/ses-*/eeg/*_eeg.edf')):
        tsv = os.path.join(out, os.path.relpath(edf, root).replace('_eeg.edf', '_events.tsv'))  # the layout szcore_evaluation expects
        if os.path.exists(tsv):  # done by an earlier, stopped run
            continue
        write_tsv(tsv, *predict_windows(edf, model))
        print(tsv)
