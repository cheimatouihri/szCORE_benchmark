# Runs MR-EEGWaveNet (Hassan et al., APSIPA 2025) over every recording of a SzCORE BIDS dataset and writes one
# events TSV per recording, for szcore-evaluation.
#
# usage: python szcore/szcore_predict.py <bids_root> <out_dir> <model> [scale]
#   <bids_root> one dataset (e.g. /ro/szcore/bids/seizeit) -> TSVs in <out_dir>
#               or the folder of all datasets (/ro/szcore/bids) -> every dataset except TRAINED_ON,
#               TSVs in <out_dir>/<dataset>
#   <model>  one checkpoint (.pt), used for every recording, e.g. results/reproduced/PN00_run0/model.pt
#            or a glob of checkpoints, e.g. 'results/reproduced/PN*_run0/model.pt' (quote it): the models vote and a
#            window is seizure if more than half of them predict p > 0.5 (majority vote, as ESL's SzCORE
#            EEGWaveNet 2021 does with its fold models); ECOD is then applied as in the paper
#            or a pattern with PNXX, e.g. results/reproduced/PNXX_run0/model.pt (the default in stages.toml):
#              Siena: leave-one-subject-out, sub-XX uses the model trained without patient PNXX (sub-00 = PN00);
#              any other dataset: majority vote of all the LOSO models (PNXX -> PN*), as for a glob above.
#            ({pt} is accepted too, but stages.toml would try to fill it, so use PNXX there.)
#   [scale]  input unit the model was trained with: 1e6 = microvolts (variant "reproduced", default),
#            1 = volts (released models and variant "original").
#   env SHARD=k/n (optional): process only recordings k, k+n, k+2n, ... so n jobs can share one dataset
#            (speed only: each recording is predicted independently, so the TSVs are identical).

import glob
import os
import sys

import mne
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'reproduce'))                # our reproduction (helpers.py)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'shared'))      # <repo>/shared/szcore_utils.py
from helpers import CHANNELS, FS, WIN, ecod_mask, load_model            # noqa: E402
from szcore_utils import iter_recordings, norm_channel_name, recording_info, write_tsv  # noqa: E402

# GPU if the job has one (speed only), else CPU as before.
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


@torch.no_grad()
def predict(model, X, bs=64):
    """helpers.predict, on DEVICE: seizure probability per window."""
    probs = []
    for i in range(0, len(X), bs):
        _, _, p = model(torch.from_numpy(X[i:i + bs]).to(DEVICE))
        probs.append(p[:, 1].cpu().numpy())
    return np.concatenate(probs)


# Datasets the model was trained on are not scored, as in the SzCORE challenge paper (Table 6), except Siena with
# the PNXX pattern: leave-one-subject-out, so each patient is unseen by its model.
TRAINED_ON = {'siena'}


def preprocess(raw, scale):
    """Same steps as helpers.load_recording, on the BIDS channels (names like 'Fp1-Avg')."""
    names = {norm_channel_name(c): c for c in raw.ch_names}             # 'Fp1-Avg' -> 'FP1'; T3/T7 both accepted
    order = [names[norm_channel_name(c)] for c in CHANNELS]
    raw = raw.copy().pick(order).reorder_channels(order)                # 19 channels, paper order
    raw.resample(FS, verbose='ERROR')           # 256 -> 500 Hz (the model's input size is fixed to 10 s at 500 Hz)
    raw.filter(1.0, 60.0, method='fir', verbose='ERROR')
    raw.notch_filter(50.0, verbose='ERROR')
    return raw.get_data().astype(np.float32) * scale


def windows(data):
    """Non-overlapping 10 s windows (trailing partial window dropped), as helpers.segment."""
    n = int(WIN * FS)
    n_seg = data.shape[1] // n
    X = data[:, :n_seg * n].reshape(data.shape[0], n_seg, n).transpose(1, 0, 2)
    return np.ascontiguousarray(X), np.arange(n_seg) * WIN


def is_ensemble(pattern):
    return any(c in pattern for c in '*?[')


def is_loso(pattern):
    return 'PNXX' in pattern or '{pt}' in pattern


def model_path(pattern, rel, dataset):
    """'PNXX' (or '{pt}') in the pattern: on Siena -> PN.. of the BIDS subject sub-.. (epilepsy2bids: PN00 = sub-00),
    i.e. leave-one-subject-out; on any other dataset -> PN*, i.e. the vote of all the LOSO models."""
    pt = 'PN' + rel.split('/')[0][-2:] if dataset == 'siena' else 'PN*'
    return pattern.replace('PNXX', pt).replace('{pt}', pt)


def run_dataset(root, out, pattern, scale, loaded):
    dataset = os.path.basename(root.rstrip('/'))
    k, n = map(int, os.environ.get('SHARD', '0/1').split('/'))   # SHARD=k/n: only every n-th recording, from k
    for i, (edf, rel) in enumerate(iter_recordings(root)):
        if i % n != k:                           # another job (shard) handles it; outputs are the same either way
            continue
        tsv = os.path.join(out, rel)
        if os.path.exists(tsv):                  # done by an earlier, stopped run
            continue
        path = model_path(pattern, rel, dataset)
        if path not in loaded:
            paths = sorted(glob.glob(path)) if is_ensemble(path) else [path]
            if not paths or not all(os.path.exists(p) for p in paths):
                raise SystemExit(f'no model for {rel}: {path}')
            loaded[path] = [load_model(p).to(DEVICE) for p in paths]
            print(f'{len(paths)} model(s) on {DEVICE}: {", ".join(os.path.basename(os.path.dirname(p)) for p in paths)}', flush=True)
        raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
        info = recording_info(raw)               # duration and start of the original recording
        try:
            data = preprocess(raw, scale)
        except KeyError as e:                    # e.g. CHB-MIT: bipolar channels only, no 19 referential electrodes
            print(f'skip {root}: montage not supported (missing {e})', flush=True)
            return
        X, starts = windows(data)
        if len(X):
            probs = np.stack([predict(m, X) for m in loaded[path]])        # (n_models, n_windows)
            prob = probs.mean(axis=0)
            vote = ((probs > 0.5).mean(axis=0) > 0.5).astype(int)          # majority vote (one model: p > 0.5)
            post = vote & ecod_mask(X)
        else:
            prob, post = np.zeros(0), np.zeros(0, int)
        npz = os.path.join(out.rstrip('/') + '_probs', rel.replace('_events.tsv', '.npz'))   # outside the TSV tree
        os.makedirs(os.path.dirname(npz), exist_ok=True)
        np.savez(npz, starts=starts, prob=prob, post=post, duration=info[0])
        write_tsv(tsv, starts, post, WIN, info)
        print(rel, f'{int(post.sum())} seizure windows', flush=True)


if __name__ == '__main__':
    root, out, pattern = sys.argv[1].rstrip('/'), sys.argv[2], sys.argv[3]
    scale = float(sys.argv[4]) if len(sys.argv) > 4 else 1e6
    loaded = {}
    if glob.glob(os.path.join(root, 'sub-*')):                       # one dataset
        run_dataset(root, out, pattern, scale, loaded)
    else:                                                             # folder of datasets
        for d in sorted(os.listdir(root)):
            if not glob.glob(os.path.join(root, d, 'sub-*')):
                continue
            if d in TRAINED_ON and not is_loso(pattern):              # with PNXX, Siena is run leave-one-subject-out
                print(f'skip {d} (training data)', flush=True)
                continue
            print(f'=== {d} ===', flush=True)
            run_dataset(os.path.join(root, d), os.path.join(out, d), pattern, scale, loaded)