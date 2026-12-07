import sys, os
from argparse import Namespace
import numpy as np, mne, torch
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'upstream', 'EEGMamba'))  # the authors' modules (models, utils)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'shared'))
import szcore_io

# Training channels in training order (CHB-MIT bipolar montage)
TRAIN_NAMES = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
               'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2']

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


def predict_probs(edf, model):
    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
    info = szcore_io.recording_info(raw)               # (duration, start), taken before any resampling
    if raw.info['sfreq'] != FS:
        raw.resample(FS, verbose=False)
    sig = szcore_io.load_bipolar(raw, TRAIN_NAMES)     # (16, n_samples) in uV, training order
    n = sig.shape[1] // (FS * WINDOW_S)                # full windows only, as in training; a trailing partial window is dropped
    if n == 0:
        return np.zeros(0), np.zeros(0), info
    X = sig[:, :n * FS * WINDOW_S].reshape(16, n, FS * WINDOW_S).transpose(1, 0, 2)   # (N, 16, 2560)
    X = signal.resample(X, MODEL_FS_SAMPLES, axis=2)                                  # FFT resample, as in training
    X = (X.reshape(n, 16, WINDOW_S, 200) / SCALE).astype(np.float32)                  # (N, 16, 10 patches, 200)
    probs = []
    with torch.no_grad():
        for i in range(0, n, BATCH_SIZE):
            out = model(torch.from_numpy(X[i:i + BATCH_SIZE]).to(DEVICE))
            probs.append(torch.sigmoid(out).cpu().numpy())  # model returns one logit per window, shape (B,)
    return np.arange(n) * WINDOW_S, np.concatenate(probs), info


if __name__ == '__main__':
    root, out, model = sys.argv[1], sys.argv[2], load_model(sys.argv[3])
    thresholds = [float(t) for t in (sys.argv[4] if len(sys.argv) > 4 else '0.5').split(',')]
    for edf, rel in szcore_io.iter_recordings(root):
        starts, probs, info = predict_probs(edf, model)
        for t in thresholds:
            path = szcore_io.output_path(out, rel, t if len(thresholds) > 1 else None)
            szcore_io.write_tsv(path, starts, (probs > t).astype(int), WINDOW_S, info)
        print(rel)
