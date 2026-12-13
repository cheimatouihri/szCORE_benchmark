# Runs a trained EvoBrain checkpoint (best.pth.tar from the TUSZ detection run) over every recording of a SzCORE BIDS
# dataset and writes one events TSV per recording, for szcore-evaluation.
# usage: python szcore/szcore_predict.py <bids_root> <out_dir> <best.pth.tar> [--threshold 0.3,0.5,0.7]
#
# Preprocessing replicates the authors' TUSZ detection pipeline (data/dataloader_detection_modified.py):
#   19 referential channels (microvolts) -> scipy.signal.resample to 200 Hz -> non-overlapping 12 s clips -> 12 x 1 s slices
#   -> log amplitude of the FFT (100 positive bins) -> x = (feature - mean) / std with the training statistics;
#   adj = per-time-step top-3 directed correlation graph built from the unstandardized features.
import sys, os, argparse, json, pickle, warnings
from argparse import Namespace
import numpy as np, mne, torch
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'upstream', 'EvoBrain'))  # the authors' modules (model, data, utils)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'shared'))
import szcore_utils

# constants.py INCLUDED_CHANNELS (without the 'EEG ' prefix), in training order
CHANNELS = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'CZ', 'PZ']
FS_MODEL = 200  # frequency (in Hz) expected by model, to resample input test data to
STEP_S = 1  # args.time_step_size
TOP_K = 3  # args.top_k

MODEL_MODULE = 'model.EvoBrain'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(ckpt_path, args):
    """ Load model to generate predictions. """
    import importlib
    if DEVICE.type != 'cuda':
        warnings.warn('EvoBrain uses mamba_ssm.Mamba, whose kernels need CUDA: expect a failure on CPU.')
    args.device = str(DEVICE)
    model = importlib.import_module(MODEL_MODULE).EvoBrain_classification(
        args=args, num_classes=args.num_classes, device=DEVICE)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)   # dict: epoch, model_state, optimizer_state
    model.load_state_dict(ckpt['model_state'], strict=True)
    return model.to(DEVICE).eval()


def load_scalers(scaler_dir, max_seq_len):
    """Per-channel mean / std arrays of shape (1, 19, 1), fitted on the training clips' log-FFT features by the
    preprocessing script, as used by utils.StandardScaler. They broadcast against (n, T, 19, 100)
    (where n is the number of clips)."""
    out = []
    for kind in ('means', 'stds'):
        with open(os.path.join(scaler_dir, f'{kind}_seq2seq_fft_{max_seq_len}s_szdetect_single.pkl'), 'rb') as f:
            out.append(pickle.load(f))   # numpy pickles written by the authors' preprocessing
    return out


def resample(sig, fs):
    """Authors' resample script: resampleData(signals, to_freq=200, window_size=int(n_samples / fs)), i.e. one
    scipy.signal.resample over the whole recording to 200 * floor(duration in s) samples."""
    if fs == FS_MODEL:
        return sig
    return signal.resample(sig, FS_MODEL * int(sig.shape[1] / fs), axis=1)


def log_fft(slices):
    """data_utils_modified.computeFFT: log amplitude of the positive half of the FFT. (..., 200) -> (..., 100)."""
    n = slices.shape[-1]
    amp = np.abs(np.fft.fft(slices, n=n, axis=-1)[..., :n // 2])
    amp[amp == 0.0] = 1e-8
    return np.log(amp)


def build_adj(feat, top_k=TOP_K):
    """(n, T, 19, D) un-standardized features -> (n, T, 19, 19) float32 adjacency. n is number of clips, 
    T is number of time steps (12 for 12s clip), D is number of features per channel per time step.
    Same as SeizureDataset._get_indiv_graphs per time step: normalized cross-correlation (a dot product for equal
    length signals), abs, diagonal 1, then keep each node's top-k outgoing edges plus the diagonal."""
    dot = feat @ feat.swapaxes(-1, -2)
    norm = np.sqrt(np.einsum('ntcd,ntcd->ntc', feat, feat))
    denom = norm[..., :, None] * norm[..., None, :]
    ok = denom != 0
    adj = np.abs(np.where(ok, dot / np.where(ok, denom, 1.0), dot)).astype(np.float32)
    idx = np.arange(adj.shape[-1])
    adj[..., idx, idx] = 1.0
    no_self = adj.copy()
    no_self[..., idx, idx] = 0
    top = np.argsort(-no_self, axis=-1)[..., :top_k]
    mask = np.zeros(adj.shape, dtype=bool)
    mask[..., idx, idx] = True
    np.put_along_axis(mask, top, True, axis=-1)
    return adj * mask


def predict_probs(edf, model, args, scalers, batch_size):
    """ Inference step:
        Converts input test data from BIDS EEG dataset into format expected by the model. Then uses the model 
        to score each test data clip for seizure activity. Sigmoid converts logits to probabilities.
        Returns clip start times (s), probability per clip, and recording info for one .edf file.
    """
    window_s = args.max_seq_len  # clip length in seconds used for training
    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)  # raw is TEST EEG recording data from EDF file
    info = szcore_utils.recording_info(raw)  # get TEST recording duration and start
    fs = raw.info['sfreq']  # original sampling frequency of test recording
    # accord TEST data montage (channel order) with that of TRAINING data.
    # sig is TEST data, shape (n_channels (19), n_measurements), in microvolts.
    sig = szcore_utils.load_referential(raw, CHANNELS)
    sig = resample(sig, fs)  # resample test data frequency to match training
    n = sig.shape[1] // (window_s * FS_MODEL)  # number of clips (full ones only, as in training)
    if n == 0:
        return np.zeros(0), np.zeros(0), info
    # transform input data into the format the model expects
    steps = window_s // STEP_S
    # cut the recording into clips
    sig = sig[:, :n * window_s * FS_MODEL].reshape(len(CHANNELS), n, steps, STEP_S * FS_MODEL)
    feat = log_fft(sig.transpose(1, 2, 0, 3))  # (n_clips, T, 19, 100)
    adj = build_adj(feat)  # from un-standardized features
    mean, std = scalers
    x = ((feat - mean) / std).astype(np.float32)  # z-normalize
    probs = []
    with torch.no_grad():
        # loop over test data batches
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(x[i:i + batch_size]).to(DEVICE)
            ab = torch.from_numpy(adj[i:i + batch_size]).to(DEVICE)
            seq_lengths = torch.full((len(xb),), window_s, dtype=torch.long, device=DEVICE)
            # generate predictions based on transformed input data
            logits, _ = model(xb, seq_lengths, ab)
            # Model returns one logit per window. Use sigmoid to transform logit to probability.
            probs.append(torch.sigmoid(logits.reshape(-1)).cpu().numpy())
    return np.arange(n) * window_s, np.concatenate(probs), info


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('bids_root')
    p.add_argument('out_dir')
    p.add_argument('checkpoint', help='best.pth.tar; args.json is read from the same folder unless --args_json is given')
    p.add_argument('--threshold', default='0.5', help='probability threshold, or a comma-separated list for a sweep')
    p.add_argument('--args_json', default=None)
    p.add_argument('--scaler_dir', default=os.path.join(HERE, '..', 'upstream', 'EvoBrain', 'data',
                                                        'file_markers_detection_modified'))
    p.add_argument('--batch_size', type=int, default=None, help='default: test_batch_size from args.json')
    cli = p.parse_args()

    with open(cli.args_json or os.path.join(os.path.dirname(os.path.abspath(cli.checkpoint)), 'args.json')) as f:
        args = Namespace(**json.load(f))
    torch.manual_seed(args.rand_seed)   # the Laplacian positional encoding flips eigenvector signs at random
    model = load_model(cli.checkpoint, args)
    scalers = load_scalers(cli.scaler_dir, args.max_seq_len)
    batch_size = cli.batch_size or args.test_batch_size
    thresholds = [float(t) for t in cli.threshold.split(',')]

    # loop over each EEG recording in test dataset
    for edf, rel in szcore_utils.iter_recordings(cli.bids_root):
        starts, probs, info = predict_probs(edf, model, args, scalers, batch_size)
        for t in thresholds:
            path = szcore_utils.output_path(cli.out_dir, rel, t if len(thresholds) > 1 else None)
            # pass windows and prediction to generate output prediction TSV
            szcore_utils.write_tsv(path, starts, (probs > t).astype(int), args.max_seq_len, info)
        print(rel)