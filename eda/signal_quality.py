"""Step 2 of the EDA: signal quality of every channel of every recording (or a random sample of recordings).
"""
import csv
import glob
import os
import random
import sys

import mne
import numpy as np
from scipy.signal import welch

DATASET = sys.argv[1]
BIDS = sys.argv[2] if len(sys.argv) > 2 else "data/bids"
OUT = sys.argv[3] if len(sys.argv) > 3 else "eda/results"
FLAT_UV = 1.0          # a 1 s segment with std below 1 uV is treated as flat (normal scalp EEG is ~10-100 uV)
ARTIFACT_FACTOR = 4.0  # a channel is "in artifact" in a second where its std exceeds 4x the median channel's

def peak_ratio(fr, p, f0):
    """Mean power in f0 +/- 0.5 Hz divided by mean power in f0 - 5..2 Hz and f0 + 2..5 Hz (nan above Nyquist)."""
    peak = p[(fr >= f0 - 0.5) & (fr <= f0 + 0.5)]
    side = p[((fr >= f0 - 5) & (fr <= f0 - 2)) | ((fr >= f0 + 2) & (fr <= f0 + 5))]
    return peak.mean() / side.mean() if len(peak) and len(side) and side.mean() > 0 else np.nan


files = sorted(glob.glob(os.path.join(BIDS, DATASET, "sub-*", "ses-*", "eeg", "*_eeg.edf")))
if os.environ.get("N_RECORDINGS"):
    random.Random(0).shuffle(files)
    files = sorted(files[:int(os.environ["N_RECORDINGS"])])
k, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
files = files[k::n]
os.makedirs(OUT, exist_ok=True)
out = os.path.join(OUT, f"quality_{DATASET}" + (f"_{k}" if n > 1 else "") + ".csv")
done = set()
if os.path.exists(out):                                    
    with open(out) as fh:
        header = fh.readline().strip().split(",")
    if "artifact_pct" not in header:                       
        os.rename(out, out + ".old")
    else:
        done = {r["recording"] for r in csv.DictReader(open(out))}
print(f"{DATASET}: {len(files)} recordings ({len(done)} already done) -> {out}", flush=True)

fields = ["dataset", "subject", "recording", "channel", "robust_std_uv", "rel_amp", "flat_pct", "artifact_pct",
          "line50_ratio", "line60_ratio"]
new = not os.path.exists(out)
with open(out, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    for i, f in enumerate(files):
        rel = os.path.relpath(f, os.path.join(BIDS, DATASET))
        if rel in done:
            continue
        raw = mne.io.read_raw_edf(f, preload=True, verbose="ERROR")    
        fs = raw.info["sfreq"]
        data = raw.get_data()
        n_sec = data.shape[1] // int(fs)
        sec_std = data[:, : n_sec * int(fs)].reshape(len(raw.ch_names), n_sec, int(fs)).std(axis=2)   # (channels, s)
        sec_med = np.median(sec_std, axis=0)
        in_artifact = sec_std > ARTIFACT_FACTOR * np.where(sec_med > 0, sec_med, np.inf)
        rows = []
        for c, ch in enumerate(raw.ch_names):
            x = data[c] * 1e6  # volts -> microvolts
            if len(x) < fs:
                continue
            rstd = 1.4826 * np.median(np.abs(x - np.median(x)))
            seg = x[: len(x) // int(fs) * int(fs)].reshape(-1, int(fs))
            flat = 100 * np.mean(seg.std(axis=1) < FLAT_UV)
            fr, p = welch(x, fs=fs, nperseg=int(4 * fs))
            l50, l60 = peak_ratio(fr, p, 50), peak_ratio(fr, p, 60)
            rows.append(dict(dataset=DATASET, subject=rel.split(os.sep)[0], recording=rel, channel=ch,
                             robust_std_uv=rstd, flat_pct=flat, artifact_pct=100 * in_artifact[c].mean(),
                             line50_ratio=l50, line60_ratio=l60))
        med = np.median([r["robust_std_uv"] for r in rows]) if rows else np.nan
        for r in rows:
            r["rel_amp"] = r["robust_std_uv"] / med if med > 0 else np.nan
        w.writerows(rows)
        fh.flush()
        del raw, data, sec_std
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(files)}", flush=True)
print("done", flush=True)