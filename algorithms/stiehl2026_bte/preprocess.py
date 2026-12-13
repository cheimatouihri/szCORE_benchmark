# TUSZ v2.0.3 -> 2 s windows of the behind-the-ear subset [P7, T7, P8, T8] (paper Sec. II-A, II-B)
# usage: [WORKERS=n] python preprocess.py <tusz_v2.0.3_root> <out_dir>   (WORKERS: processes, default one per CPU core)
import sys, os, re, glob
from math import gcd
from multiprocessing import Pool
import numpy as np, mne
from scipy.signal import resample_poly, iirnotch, filtfilt, butter, sosfiltfilt

FS, WIN = 256, 512
ALT = [('T5', 'P7'), ('T3', 'T7'), ('T6', 'P8'), ('T4', 'T8')]  # old / new 10-20 names
NOTCH = iirnotch(60, 30, FS)
HP, LP = butter(1, 1, 'highpass', fs=FS, output='sos'), butter(4, 25, 'lowpass', fs=FS, output='sos')
mne.set_log_level('ERROR')


def read_csv(path):
    rows = [l.strip().split(',') for l in open(path) if l[0] != '#' and not l.startswith('channel')]
    return [(float(r[1]), float(r[2]), r[3]) for r in rows if len(r) >= 4]


def process(args):
    edf, split = args
    try:
        age = re.search(r'Age:\s*(\d+)', open(edf, 'rb').read(88).decode('latin1'))
        raw = mne.io.read_raw_edf(edf, preload=False)
        names = {re.sub(r'^EEG ', '', n.upper()).split('-')[0]: n for n in raw.ch_names}
        picks = [next((names[a] for a in alt if a in names), None) for alt in ALT]
        fs = int(round(raw.info['sfreq']))
        if not age or int(age.group(1)) < 18 or raw.n_times / fs < 3 or None in picks:
            return None

        # resample to 256 Hz, 60 Hz notch, 1-25 Hz zero-phase Butterworth band-pass (in uV)
        g = gcd(fs, FS)
        x = resample_poly(raw.get_data(picks=picks) * 1e6, FS // g, fs // g, axis=1)
        x = sosfiltfilt(LP, sosfiltfilt(HP, filtfilt(*NOTCH, x, axis=1), axis=1), axis=1)

        # 2 s windows; 0.5 s overlap for training, none for dev/eval
        hop = WIN * 3 // 4 if split == 'train' else WIN
        w = np.lib.stride_tricks.sliding_window_view(x, WIN, axis=1)[:, ::hop].transpose(1, 0, 2)
        t0 = np.arange(len(w)) * hop / FS
        t1 = t0 + WIN / FS
        overlap = lambda rows: np.array([np.clip(np.minimum(t1, b) - np.maximum(t0, a), 0, None) for a, b, _ in rows]).reshape(-1, len(w))

        # labels: seizure if >= 50 % of the window is annotated seizure
        bi = read_csv(edf[:-4] + '.csv_bi')
        y = overlap([r for r in bi if r[2] == 'seiz']).sum(0) >= WIN / FS / 2
        bckg = overlap([r for r in bi if r[2] == 'bckg']).sum(0) >= WIN / FS / 2
        types = [r for r in read_csv(edf[:-4] + '.csv') if r[2] != 'bckg']
        typ = np.array([r[2] for r in types])[overlap(types).argmax(0)] if types else np.full(len(w), 'seiz')
        typ = np.where(y, typ, 'bckg')

        # plausibility check; train/dev keep only annotated windows, eval treats unannotated as background
        sd = w.std(2)
        keep = (sd <= 5000).all(1) & ~(sd <= 0.01).all(1) & (y | bckg | (split == 'eval'))
        return w[keep].astype(np.float16), y[keep], typ[keep]
    except Exception as e:
        print('skip', edf, e)
        return None


if __name__ == '__main__':
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for split in ['train', 'dev', 'eval']:
        files = sorted(glob.glob(f'{root}/edf/{split}/**/*.edf', recursive=True))
        ys, ts, rec = [], [], []
        with open(f'{out}/{split}_x.f16', 'wb') as fx, Pool(int(os.environ.get('WORKERS', os.cpu_count()))) as pool:
            for i, r in enumerate(pool.imap(process, [(f, split) for f in files], chunksize=4)):
                if r is not None and len(r[1]):
                    fx.write(r[0].tobytes())
                    ys.append(r[1]); ts.append(r[2]); rec.append(np.full(len(r[1]), i))
        y = np.concatenate(ys)
        np.savez(f'{out}/{split}.npz', y=y, type=np.concatenate(ts), rec=np.concatenate(rec), files=np.array(files))
        print(f'{split}: {len(set(np.concatenate(rec)))}/{len(files)} recordings, {len(y)} windows, {y.mean():.2%} seizure')
