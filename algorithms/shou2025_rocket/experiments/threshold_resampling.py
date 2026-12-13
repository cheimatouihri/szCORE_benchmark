# NOT FROM THE AUTHORS: an experiment, not part of the reproduction. For one D-ROCKET fold model, it scores every test
# recording (that fold's TUSZ test subjects, and all of Siena) two ways and at several decision thresholds:
#   resampling: 'polyphase' = evaluate.py's windows (utils.dataloader.extract_epochs);
#               'fft' = windows resampled like the training data (MNE's default FFT method, as load_epoch_data)
#   threshold:  on the ridge classifier's score; 0 is what model.predict uses
# Events are scored as in evaluate.py (timescoring, same parameters), one row per recording, resampling and threshold.
# Only recordings with seizures are scored, as they are the ones compared with the paper.
# usage (from algorithms/shou2025_rocket): python experiments/threshold_resampling.py <model id> <siena root> <out.csv> [datasets] [max recordings]
import sys, os, re, numpy as np, pandas as pd, joblib, yaml, mne
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, 'upstream')
from utils.dataloader import extract_epochs, extract_event_info, get_data_from_epochs, get_ids_from_filename, get_path_from_ids
from utils.new_dataloader import read_all_events
from timescoring.annotations import Annotation
from timescoring import scoring

THRESHOLDS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
PARAM = scoring.EventScoring.Parameters(toleranceStart=30, toleranceEnd=60, minOverlap=0, maxEventDuration=100000,
                                        minDurationBetweenEvents=90)  # evaluate.py's
mne.set_log_level('ERROR')

model_id, siena_root, out = sys.argv[1:4]
datasets = sys.argv[4].split(',') if len(sys.argv) > 4 else ['TUSZ', 'Siena']
limit = int(sys.argv[5]) if len(sys.argv) > 5 else None
config = yaml.safe_load(open(f'models/{model_id}_config.yaml'))
model = joblib.load(f'models/{model_id}.pkl')
fold, epoch = int(re.search(r'split_(\d+)', model_id).group(1)), config['epoch_duration']


def scores(X):  # DetachRocket.predict without its last step: the ridge score, positive = seizure
    F = model._scaler.transform(np.asarray(model._full_transformer.transform(X)))[:, model._feature_mask]
    return model._classifier.decision_function(F)


def windows(edf, tsv, how):
    if how == 'polyphase':  # exactly evaluate.py's windows
        seg = get_data_from_epochs(extract_epochs(edf, extract_event_info(tsv, epoch), 2.0, 0, epoch, 0, inference=True))
        if not seg:
            return None, None
        return np.concatenate([s['epoch'] for s in seg]).astype(np.float32), np.concatenate([s['time_start'] for s in seg])
    raw = mne.io.read_raw_edf(edf, preload=True)
    raw.resample(config['sample_rate'])  # MNE's default (FFT) method, as the training loader
    if raw._last_time < epoch:
        return None, None
    e = mne.make_fixed_length_epochs(raw, duration=epoch)
    return e.get_data().astype(np.float32), e.events[:, 0] / raw.info['sfreq']


def recordings(root, subjects):  # the same recordings, in the same order, as evaluate.py
    ids = []
    for r, _, files in os.walk(root):
        for f in sorted(files):
            if f.endswith('.edf'):
                s, se, t, ru = get_ids_from_filename(f)
                if subjects is None or s in subjects:
                    ids.append(dict(subject_id=s, session_id=se, task_id=t, run_id=ru))
    return ids[:limit]


roots = {'Siena': (siena_root, None)}
if 'TUSZ' in datasets:  # this fold's test subjects, as evaluate.py finds them
    _, (sz, bg) = read_all_events(config)
    subjects, labels = np.concatenate([sz, bg]), np.concatenate([np.ones(len(sz)), np.zeros(len(bg))])
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=config['split_seed']).split(subjects, labels)
    roots['TUSZ'] = (config['bids_root'], set(next(subjects[te] for k, (_, te) in enumerate(splits, 1) if k == fold)))

rows, checked = [], False
for dataset in datasets:
    root, subjects = roots[dataset]
    for i, ids in enumerate(recordings(root, subjects)):
        edf, tsv = (get_path_from_ids(ids, root, get_abs_path=True, file_format=f) for f in ['edf', 'tsv'])
        df = pd.read_csv(tsv, sep='\t')
        ref_events = [(int(r.onset), int(r.onset + r.duration)) for r in df.itertuples() if r.eventType != 'bckg']
        if not ref_events:  # only recordings with seizures are compared; skipping the rest makes TUSZ ~5x faster
            continue
        raw = mne.io.read_raw_edf(edf, preload=False)
        fs = raw.info['sfreq'] / 2  # as evaluate.py
        n = int(raw._last_time * fs)
        ref = Annotation(ref_events, fs, n)
        for how in ['polyphase', 'fft']:
            X, t0 = windows(edf, tsv, how)
            if X is None:
                continue
            s = scores(X)
            if how == 'polyphase' and not checked:  # the scores reproduce model.predict at threshold 0
                assert ((s > 0).astype(int) == np.asarray(model.predict(X)).astype(int)).all()
                checked = True
            for th in THRESHOLDS:
                ev = scoring.EventScoring(ref, Annotation([(a, a + epoch) for a in t0[s > th]], fs, n), PARAM)
                rows.append(dict(dataset=dataset, resampling=how, threshold=th, subject=ids['subject_id'],
                                 seizures=len(ref_events), f1=ev.f1, fpRate=ev.fpRate))
        if i % 50 == 0:
            print(dataset, i, flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)

d = pd.DataFrame(rows)
d.to_csv(out, index=False)
summary = d[d.seizures > 0].groupby(['dataset', 'resampling', 'threshold']).agg(
    F1=('f1', 'mean'), FA_per_24h=('fpRate', 'mean'), recordings=('f1', 'size'))  # recordings with seizures, as compared
print(summary.round(2).to_string())
