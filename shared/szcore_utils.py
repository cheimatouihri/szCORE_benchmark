"""Shared SzCORE input/output helpers

Every algorithm's szcore_predict.py does the same three things around its own model:
  1. loop over the BIDS recordings and choose where each events TSV goes,
  2. read the EEG channels it was trained on from the BIDS montage (common average, 19 channels, 256 Hz),
  3. turn per-window predictions into seizure events and write them in SzCORE's TSV format.
"""
import glob
import os

import numpy as np
from epilepsy2bids.annotations import Annotations

# The BIDS files may use the old 10-20 names (T3/T4/T5/T6) and the training data the new ones (T7/T8/P7/P8),
# or the other way round. Both sides are mapped to the new names before matching.
ALIASES = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}


def norm_channel_name(name):
    """'T3-Avg' -> 'T7', 'fp1-f7' -> 'FP1-F7', 'T5' -> 'P7'."""
    name = name.upper().replace('-AVG', '')
    return '-'.join(ALIASES.get(p, p) for p in name.split('-'))


# recordings 
def iter_recordings(bids_root):
    """Yields (edf_path, relative events path) for every recording, in the layout szcore_evaluation expects."""
    for edf in sorted(glob.glob(f'{bids_root}/sub-*/ses-*/eeg/*_eeg.edf')):
        yield edf, os.path.relpath(edf, bids_root).replace('_eeg.edf', '_events.tsv')


def output_path(out_dir, rel, threshold=None):
    """<out_dir>/<rel>, or <out_dir>/thr_<t>/<rel> when several thresholds are written."""
    return os.path.join(out_dir, rel) if threshold is None else os.path.join(out_dir, f'thr_{threshold}', rel)


def recording_info(raw):
    """Duration in seconds and start date-time, both needed by write_tsv."""
    return raw.n_times / raw.info['sfreq'], raw.info['meas_date']


# channels
def _name_map(raw):
    return {norm_channel_name(c): c for c in raw.ch_names}


def load_referential(raw, channels, scale=1e6):
    """(len(channels), n_samples) array in the given order, in microvolts by default (scale=1 for volts).
    Extra channels are ignored."""
    names = _name_map(raw)
    order = [names[norm_channel_name(c)] for c in channels]
    return raw.copy().pick(order).reorder_channels(order).get_data() * scale


def load_bipolar(raw, pairs):
    """(len(pairs), n_samples) bipolar signals in microvolts, e.g. pairs=['FP1-F7', 'F7-T7', ...].

    If the file already holds those bipolar channels they are read directly. Otherwise each pair is rebuilt
    from the referential channels: the difference of two common-average channels equals the bipolar difference.
    """
    names = _name_map(raw)
    wanted = [norm_channel_name(p) for p in pairs]
    if all(p in names for p in wanted):
        return load_referential(raw, pairs)
    electrodes = list(dict.fromkeys(e for p in wanted for e in p.split('-')))
    ref = dict(zip(electrodes, load_referential(raw, electrodes, scale=1)))  # subtract in volts, then scale,
    return np.stack([ref[a] - ref[b] for a, b in (p.split('-') for p in wanted)]) * 1e6  # as the existing scripts do


# events
def windows_to_events(starts, y, window_s):
    """Seizure windows -> [[onset, end], ...] in seconds; touching or overlapping windows become one event."""
    events = []
    for t in np.asarray(starts)[np.asarray(y) == 1]:
        if events and events[-1][1] >= t:
            events[-1][1] = max(events[-1][1], t + window_s)
        else:
            events.append([float(t), float(t + window_s)])
    return events


def postprocess(events, min_duration=0.0, merge_gap=0.0):
    """Optional, off by default: merge events closer than merge_gap s, then drop events shorter than min_duration s.
    Note that SzCORE's event scoring already merges events less than 90 s apart."""
    merged = []
    for on, off in events:
        if merged and on - merged[-1][1] < merge_gap:
            merged[-1][1] = max(merged[-1][1], off)
        else:
            merged.append([on, off])
    return [e for e in merged if e[1] - e[0] >= min_duration]


def write_tsv(path, starts, y, window_s, info, min_duration=0.0, merge_gap=0.0):
    """Writes one SzCORE events TSV (epilepsy2bids format); a single bckg row if there is no event.
    info = recording_info(raw)."""
    duration, start = info
    events = postprocess(windows_to_events(starts, y, window_s), min_duration, merge_gap)
    annotations = Annotations.loadEvents(events, duration)
    for a in annotations.events:
        a['dateTime'] = start or 'n/a'          # recording start, as in the dataset's own events.tsv
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    annotations.saveTsv(path)