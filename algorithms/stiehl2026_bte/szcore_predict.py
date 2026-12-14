# SzCORE test: run a trained model over every recording of a SzCORE (BIDS) dataset and write one events TSV per
# recording, for SzCORE's scorer. Signals as in preprocess.py (P7/T7/P8/T8, 256 Hz, notch, 1-25 Hz, back-to-back 2 s
# windows), inputs and model as in train.py, seizure if p >= the run's dev threshold; touching seizure windows become
# one event. SzCORE's common average reference cancels in the montages, so it matches TUSZ's referential input.
# usage: python szcore_predict.py <bids_root> <out_dir> <run_dir, e.g. runs/merged_multi_s0>
import sys, os, re, glob, json
from math import gcd
import numpy as np, mne, torch, torch.nn as nn
from scipy.signal import resample_poly, filtfilt, sosfiltfilt
from preprocess import FS, WIN, ALT, NOTCH, HP, LP

root, out, run = sys.argv[1:4]
res = json.load(open(f'{run}/results.json'))
a = res['args']
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def feats(x):  # train.py's feats, without the flip
    avg = x - x.mean(1, keepdim=True)
    bip = torch.stack([x[:, 0] - x[:, 1], x[:, 2] - x[:, 3], x[:, 0] - x[:, 2], x[:, 1] - x[:, 3]], 1)
    return avg if a['montage'] == 'avg' else bip, torch.log(torch.fft.rfft(avg).abs() ** 2 + 1e-6)


# train.py's scaler: the same seed draws the same training subsample (its generator's first use). Saved to the run's
# scaler.npz the first time, so a downloaded run (best.pt, results.json, scaler.npz) needs no training data.
if not os.path.exists(f'{run}/scaler.npz'):
    xtr = np.memmap(f"{a['data']}/train_x.f16", np.float16, 'r').reshape(-1, 4, WIN)
    t, s = feats(torch.tensor(xtr[np.sort(np.random.default_rng(a['seed']).choice(len(xtr), min(len(xtr), 20000), replace=False))], dtype=torch.float32))
    np.savez(f'{run}/scaler.npz', q=np.percentile(t.numpy(), [5, 50, 95], axis=(0, 2)), mu=s.mean(0).numpy(), sd=s.std(0).numpy())
sc = np.load(f'{run}/scaler.npz')
q5, med, q95 = torch.tensor(sc['q'], dtype=torch.float32, device=dev)[..., None]
smu, ssd = torch.tensor(sc['mu'], device=dev), torch.tensor(sc['sd'], device=dev) + 1e-6


def inputs(x):
    t, s = feats(torch.from_numpy(x).float().to(dev))
    t, s = ((t - med) / (q95 - q5)).clamp(-.5, .5), (s - smu) / ssd
    return {'lstm': (t,), 'gru': (t,), 'ft': (s,), 'merged': (t, s)}[a['model']]


# train.py's model
def conv(cin, cout, k, drop):
    return [nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(), nn.Dropout(drop)]


class Time(nn.Module):
    dim = 512

    def __init__(self, rnn):
        super().__init__()
        self.cnn = nn.Sequential(*conv(4, 32, 7, .3), *conv(32, 64, 5, .3), *conv(64, 128, 3, .4))
        self.rnn = getattr(nn, rnn)(128, 128, num_layers=2, batch_first=True, bidirectional=True)

    def forward(self, x):
        h = self.rnn(self.cnn(x).transpose(1, 2))[0]
        return torch.cat([h.mean(1), h.amax(1)], 1)


class Spec(nn.Sequential):
    dim = 1024

    def __init__(self):
        super().__init__(*conv(4, 32, 7, .3), *conv(32, 64, 5, .3), *conv(64, 128, 3, .3), *conv(128, 128, 3, .4),
                         nn.AdaptiveAvgPool1d(8), nn.Flatten())


class Net(nn.Module):
    def __init__(self, branches):
        super().__init__()
        self.branches = nn.ModuleList(branches)
        n = sum(b.dim for b in branches)
        self.head = nn.Sequential(nn.Linear(n, 256), nn.ReLU(), nn.Dropout(.4), nn.Linear(256, 64), nn.ReLU(), nn.Dropout(.4), nn.Linear(64, 2))

    def forward(self, *xs):
        return self.head(torch.cat([b(x) for b, x in zip(self.branches, xs)], 1))


model = Net({'lstm': [Time('LSTM')], 'gru': [Time('GRU')], 'ft': [Spec()], 'merged': [Time('LSTM'), Spec()]}[a['model']]).to(dev)
model.load_state_dict(torch.load(f'{run}/best.pt', map_location=dev, weights_only=True))
model.eval()


def predict(edf):
    raw = mne.io.read_raw_edf(edf, preload=False, verbose=False)
    names = {re.sub(r'^EEG ', '', n.upper()).split('-')[0]: n for n in raw.ch_names}
    fs = int(round(raw.info['sfreq']))
    g = gcd(fs, FS)
    x = resample_poly(raw.get_data(picks=[next(names[c] for c in alt if c in names) for alt in ALT]) * 1e6, FS // g, fs // g, axis=1)
    x = sosfiltfilt(LP, sosfiltfilt(HP, filtfilt(*NOTCH, x, axis=1), axis=1), axis=1)
    n = x.shape[1] // WIN
    w = x[:, :n * WIN].reshape(4, n, WIN).transpose(1, 0, 2).astype(np.float32)
    with torch.no_grad():
        p = np.concatenate([model(*inputs(w[i:i + 1024])).softmax(1)[:, 1].cpu().numpy() for i in range(0, n, 1024)] or [np.zeros(0)])
    sd = w.std(2)
    y = (p >= res['threshold']) & (sd <= 5000).all(1) & ~(sd <= 0.01).all(1)  # implausible windows: no seizure
    return y, raw.n_times / raw.info['sfreq'], raw.info['meas_date']


def write_tsv(path, y, duration, start):  # epilepsy2bids' TSV format, as in the datasets' own labels
    events = []
    for t in np.flatnonzero(y) * WIN / FS:
        if events and events[-1][1] >= t:
            events[-1][1] = t + WIN / FS
        else:
            events.append([t, t + WIN / FS])
    date = start.strftime('%Y-%m-%d %H:%M:%S') if start else 'n/a'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + '.tmp', 'w') as f:
        f.write('onset\tduration\teventType\tconfidence\tchannels\tdateTime\trecordingDuration\n')
        for t0, t1, typ in [(t0, t1, 'sz') for t0, t1 in events] or [(0, duration, 'bckg')]:
            f.write(f'{t0:.2f}\t{t1 - t0:.2f}\t{typ}\tn/a\tn/a\t{date}\t{duration:.2f}\n')
    os.replace(path + '.tmp', path)  # whole files only, so a stopped run never leaves a half-written TSV


for edf in sorted(glob.glob(f'{root}/sub-*/ses-*/eeg/*_eeg.edf')):
    tsv = os.path.join(out, os.path.relpath(edf, root).replace('_eeg.edf', '_events.tsv'))
    if os.path.exists(tsv):  # done by an earlier, stopped run
        continue
    write_tsv(tsv, *predict(edf))
    print(tsv, flush=True)
