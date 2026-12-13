"""
Shared code for reproducing MR-EEGWaveNet (Hassan et al., APSIPA 2025) on Siena.

Everything here follows the paper unless marked "OURS":
    preprocessing   19 channels (paper order), 512 -> 500 Hz, FIR 1-60 Hz, 50 Hz notch
    model           MR-EEGWaveNet-2 (MP = [10, 2]), 10 s windows
    post-processing ECOD, keep a positive window only if its anomaly score >= mean (paper Sec. 4.2,
                    upstream/ECOD-example)
    OURS            Siena annotation fixes, window labels, metrics (the authors released no code for these)
"""
import re
import sys
from datetime import timedelta
from pathlib import Path

import mne
import numpy as np
from scipy.stats import rankdata, skew
from sklearn.metrics import roc_auc_score
import torch

ALGO_DIR = Path(__file__).resolve().parents[1]          # algorithms/hassan2025_mreegwavenet
UPSTREAM = ALGO_DIR / "upstream"                        # authors' code, unchanged (commit b7de950)
RESULTS = ALGO_DIR / "results"
sys.path.insert(0, str(UPSTREAM))
from architecture import Model                          # noqa: E402  (authors' model)

# Siena patients with seizures (PN02, PN04, PN08, PN15 do not exist)
PATIENTS = ["PN00", "PN01", "PN03", "PN05", "PN06", "PN07", "PN09",
            "PN10", "PN11", "PN12", "PN13", "PN14", "PN16", "PN17"]

# Channel order as listed in the paper
CHANNELS = ["Fp1", "Fp2", "F7", "F8", "F3", "F4", "T3", "T4", "T5", "T6",
            "C3", "C4", "P3", "P4", "Fz", "Cz", "Pz", "O1", "O2"]
ALIASES = {"t7": "t3", "t8": "t4", "p7": "t5", "p8": "t6"}  # 10-10 -> 10-20 names

def load_config():
    """config.yaml of this algorithm, with paths made absolute and `patients: null` -> all."""
    import yaml
    cfg = yaml.safe_load((ALGO_DIR / "config.yaml").read_text())
    for key in [k for k in cfg if k.endswith("_dir")]:
        cfg[key] = (ALGO_DIR / cfg[key]).resolve()
    cfg["patients"] = cfg.get("patients") or PATIENTS
    bad = [p for p in cfg["patients"] if p not in PATIENTS]
    if bad:
        raise SystemExit(f"config.yaml: not Siena patients {bad}. Choose from: {' '.join(PATIENTS)}")
    if not cfg["siena_dir"].is_dir():
        raise SystemExit(f"config.yaml: siena_dir not found: {cfg['siena_dir']}")
    return cfg


FS = 500          # paper resamples 512 -> 500 Hz
MP = [10.0, 2.0]  # MR-EEGWaveNet-2 multiresolution parameters (s)
WIN = MP[0]       # 10 s windows


# ---------------------------------------------------------------- annotations (OURS)
TIME_RE = re.compile(r"(\d{1,2})[.:](\d{2})[.:](\d{2})")


def to_sec(line):
    """'19.58.36' or '19:58:36' -> seconds since midnight."""
    m = TIME_RE.search(line)
    if m is None:
        return None
    h, mi, s = map(int, m.groups())
    return h * 3600 + mi * 60 + s


def parse_seizure_list(txt_path):
    """Parse Siena's Seizures-list-PNxx.txt.
    Returns {edf_name: {'reg_start': sec_of_day, 'seizures': [(onset_s, offset_s), ...]}},
    onset/offset in seconds from the start of that EDF.
    Fixes: recordings crossing midnight, and the hour typo in PN00-3 (end 19.29.29 instead of 18.29.29)."""
    files, cur, sz_start, name = {}, None, None, None
    for line in Path(txt_path).read_text(errors="ignore").splitlines():
        low = line.lower().strip()
        if "file name" in low:
            name = line.split(":", 1)[1].strip()
            cur = files.setdefault(name, {"reg_start": None, "seizures": []})
        elif cur is None:
            continue
        elif "registration start" in low:
            cur["reg_start"] = to_sec(line)
        elif "start time" in low and "registration" not in low:
            sz_start = to_sec(line)
        elif "end time" in low and "registration" not in low and sz_start is not None:
            reg = cur["reg_start"]
            if reg is None:
                raise ValueError(f"{txt_path}: no registration start time for {name}")
            on, off = sz_start - reg, to_sec(line) - reg
            if on < 0:                     # recording crossed midnight
                on += 86400
            if off < on:
                off += 86400
            dur = off - on
            if dur > 1800 and 0 < dur - 3600 < 1800:
                print(f"  ! {name}: seizure lasts {dur:.0f} s -> hour typo, using {dur - 3600:.0f} s")
                off -= 3600
            elif dur > 1800:
                print(f"  ! {name}: seizure lasts {dur:.0f} s, check the txt")
            cur["seizures"].append((float(on), float(off)))
            sz_start = None
    return files


def match_annotations(ann, edfs):
    """Map annotated file names to the EDFs on disk (Siena typos, e.g. 'PN01.edf' vs 'PN01-1.edf')."""
    names = [e.name for e in edfs]
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace(".edf", ""))
    out = {}
    for k, v in ann.items():
        if k in names:
            target = k
        else:
            cand = [n for n in names if norm(n) in (norm(k), norm(k) + "1")]
            if not cand and len(names) == 1:
                cand = names
            if len(cand) != 1:
                print(f"  ! could not match annotated file '{k}' (candidates: {cand})")
                continue
            target = cand[0]
            print(f"  ! annotation '{k}' -> matched to '{target}'")
        if target in out:
            out[target]["seizures"] += v["seizures"]
        else:
            out[target] = {"reg_start": v["reg_start"], "seizures": list(v["seizures"])}
    return out


def load_annotations(pdir, patient):
    """Annotations of one patient, matched to its EDF files."""
    edfs = sorted(Path(pdir).glob("*.edf"))
    ann = parse_seizure_list(Path(pdir) / f"Seizures-list-{patient}.txt")
    return edfs, match_annotations(ann, edfs)


# ---------------------------------------------------------------- preprocessing (paper)
def load_recording(edf_path, scale):
    """EDF -> 19 channels (paper order) -> 500 Hz -> FIR 1-60 Hz -> 50 Hz notch.
    scale: 1 = volts (MNE's unit), 1e6 = microvolts. Returns (data (19, T) float32, mne Raw)."""
    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose="ERROR")
    lookup = {}
    for ch in raw.ch_names:                        # "EEG Fp1" -> "fp1"
        key = ch.lower().replace("eeg", "").replace("-ref", "").strip()
        lookup[ALIASES.get(key, key)] = ch
    missing = [c for c in CHANNELS if c.lower() not in lookup]
    if missing:
        raise ValueError(f"{Path(edf_path).name}: missing channels {missing}")
    raw.pick([lookup[c.lower()] for c in CHANNELS])  # keeps the given order
    raw.load_data(verbose="ERROR")                   # load only the 19 channels
    raw.resample(FS, verbose="ERROR")
    raw.filter(1.0, 60.0, method="fir", verbose="ERROR")
    raw.notch_filter(50.0, verbose="ERROR")
    return raw.get_data().astype(np.float32) * scale, raw


def check_start_time(raw, reg_start, name=""):
    """Warn if the txt registration start differs from the EDF header start time."""
    md = raw.info["meas_date"]
    if reg_start is None or md is None:
        return
    hdr = md.hour * 3600 + md.minute * 60 + md.second
    if abs(hdr - reg_start) > 1:
        print(f"  ! {name}: txt start {timedelta(seconds=reg_start)} != EDF header {timedelta(seconds=hdr)}")


def segment(data, seizures):
    """Non-overlapping 10 s windows (trailing partial window dropped).
    Label (OURS, not stated in the paper): seizure if > 50% of the window overlaps a seizure.
    Returns X (n, 19, 5000), y (n,), sz_id (n,) = index of an overlapped seizure (any overlap) or -1."""
    n = int(WIN * FS)
    n_seg = data.shape[1] // n
    X = data[:, : n_seg * n].reshape(data.shape[0], n_seg, n).transpose(1, 0, 2)
    y = np.zeros(n_seg, dtype=int)
    sz_id = np.full(n_seg, -1)
    for i in range(n_seg):
        t0, t1, ov = i * WIN, (i + 1) * WIN, 0.0
        for k, (on, off) in enumerate(seizures):
            o = max(0.0, min(t1, off) - max(t0, on))
            if o > 0:
                sz_id[i] = k
                ov += o
        y[i] = int(ov / WIN > 0.5)
    return np.ascontiguousarray(X), y, sz_id


# ---------------------------------------------------------------- model
def build_model():
    """MR-EEGWaveNet-2. tot_feat_len = 32 x (1 window of 10 s + 5 of 2 s) = 192
    (required by upstream Model, missing from the authors' README example)."""
    K = int(sum(32 * (MP[0] // s) for s in MP))
    return Model(n_chans=19, n_classes=2, feature_dim=32, Fs=FS, SEC=MP, tot_feat_len=K).float()


def load_model(path):
    model = build_model()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


@torch.no_grad()
def predict(model, X, bs=64):
    """Seizure probability per window."""
    probs = []
    for i in range(0, len(X), bs):
        _, _, p = model(torch.from_numpy(X[i:i + bs]))
        probs.append(p[:, 1].numpy())
    return np.concatenate(probs)


# ---------------------------------------------------------------- post-processing (paper)
def ecod_mask(X, chunk=4096):
    """ECOD anomaly scores on the flattened windows of one recording; True where score >= mean.
    Same scores as the authors' z-score + pyod ECOD (ECOD only uses ranks, which z-scoring
    does not change), computed in feature chunks to fit in memory."""
    Xf = X.reshape(len(X), -1)
    n, total = len(Xf), np.zeros(len(Xf))
    for j in range(0, Xf.shape[1], chunk):
        C = np.asarray(Xf[:, j:j + chunk], dtype=np.float64)
        U_l = -np.log(rankdata(C, method="max", axis=0) / n)
        U_r = -np.log(rankdata(-C, method="max", axis=0) / n)
        sk = np.sign(skew(C, axis=0))
        U_s = U_l * -1 * np.sign(sk - 1) + U_r * np.sign(sk + 1)
        total += np.maximum(np.maximum(U_l, U_r), U_s).sum(axis=1)
    return total >= total.mean()


# ---------------------------------------------------------------- metrics (OURS, from the paper's definitions)
def metrics(y, pred, prob, sz_id, n_seizures):
    """Window-level Pre/Rec/Spe (%), F1, AUC, and Det = fraction of seizures with >= 1 detected window."""
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    pre = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spe = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
    auc = roc_auc_score(y, prob) if 0 < y.sum() < len(y) else float("nan")
    detected = {s for s, p in zip(sz_id, pred) if s >= 0 and p == 1}
    det = len(detected) / n_seizures if n_seizures else float("nan")
    return dict(Pre=100 * pre, Rec=100 * rec, Spe=100 * spe, F1=f1, AUC=auc, Det=det)


def print_row(name, m):
    print(f"  {name:7s} Pre {m['Pre']:6.2f}  Rec {m['Rec']:6.2f}  Spe {m['Spe']:6.2f}  "
          f"F1 {m['F1']:.3f}  AUC {m['AUC']:.3f}  Det {m['Det']:.3f}")


# ---------------------------------------------------------------- one patient
def run_patient(siena_dir, patient, model, scale):
    """Preprocess every EDF of one patient, predict, apply ECOD, compute metrics.
    Returns (results {'raw': ..., '+ECOD': ...}, per-file outputs)."""
    pdir = Path(siena_dir) / patient
    edfs, ann = load_annotations(pdir, patient)
    ys, preds, posts, probs, ids, per_file = [], [], [], [], [], []
    offset = 0
    for edf in edfs:
        info = ann.get(edf.name, {"reg_start": None, "seizures": []})
        data, raw = load_recording(edf, scale)
        check_start_time(raw, info["reg_start"], edf.name)

        X, y, sid = segment(data, info["seizures"])
        prob = predict(model, X)
        pred = (prob > 0.5).astype(int)
        post = pred & ecod_mask(X)
        sid = np.where(sid >= 0, sid + offset, -1)   # global seizure ids
        offset += len(info["seizures"])

        print(f"  {edf.name}: {len(y)} windows | {y.sum()} seizure | {len(info['seizures'])} seizures | "
              f"{pred.sum()} predicted | {post.sum()} after ECOD")
        ys.append(y); preds.append(pred); posts.append(post); probs.append(prob); ids.append(sid)
        per_file.append(dict(file=edf.name, y=y, prob=prob, pred=pred, post=post))

    y, prob, sid = map(np.concatenate, (ys, probs, ids))
    results = {"raw": metrics(y, np.concatenate(preds), prob, sid, offset),
               "+ECOD": metrics(y, np.concatenate(posts), prob, sid, offset)}
    for k, m in results.items():
        print_row(k, m)
    return results, per_file


def save_patient(out_dir, results, per_file):
    """results.json + predictions.npz in out_dir."""
    import json
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    np.savez(out_dir / "predictions.npz",
             **{f"{f['file']}_{k}": f[k] for f in per_file for k in ("y", "prob", "pred", "post")})