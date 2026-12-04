import mne
import numpy as np
from helpers import FS, PATIENTS, WIN, load_annotations, load_config, load_recording

def seizure_starts(seizures, n_samples, stride_s):
    """Start samples of 10 s windows fully inside each seizure (stride stride_s).
    Seizures shorter than 10 s get one window centred on them."""
    n, step, starts = int(WIN * FS), int(stride_s * FS), []
    for on, off in seizures:
        a, b = int(on * FS), int(off * FS)
        s = [max(0, (a + b) // 2 - n // 2)] if b - a < n else list(range(a, b - n + 1, step))
        starts += [x for x in s if x + n <= n_samples]
    return starts


def nonseizure_candidates(seizures, n_samples):
    """Indices of non-overlapping 10 s windows with no seizure overlap."""
    keep = []
    for i in range(n_samples // int(WIN * FS)):
        t0, t1 = i * WIN, (i + 1) * WIN
        if all(t1 <= on or t0 >= off for on, off in seizures):
            keep.append(i)
    return keep


def build_patient(siena_dir, patient, cache_dir, w, rng):
    edfs, ann = load_annotations(siena_dir / patient, patient)

    # 1. headers only -> length at 500 Hz and non-seizure candidates per file
    plan = []
    for edf in edfs:
        hdr = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
        n_samples = int(np.floor(hdr.n_times * FS / hdr.info["sfreq"]))
        sz = ann.get(edf.name, {"seizures": []})["seizures"]
        plan.append((edf, sz, n_samples, nonseizure_candidates(sz, n_samples)))

    n_sz = sum(len(seizure_starts(sz, ns, w["seizure_stride_s"])) for _, sz, ns, _ in plan)
    n_cand = sum(len(c) for *_, c in plan)
    factor = w["nonseizure_pool_factor"]
    pool = n_cand if factor is None else min(n_cand, int(factor * n_sz))
    
    chosen = []
    for *_, cand in plan:
        k = int(round(pool * len(cand) / n_cand)) if n_cand else 0
        chosen.append(sorted(rng.choice(cand, size=min(k, len(cand)), replace=False)) if k else [])

    # 2. load (volts), cut windows
    n = int(WIN * FS)
    SZ, NS = [], []
    for (edf, sz, _, _), idx in zip(plan, chosen):
        data, _ = load_recording(edf, scale=1.0)
        SZ += [data[:, s:s + n] for s in seizure_starts(sz, data.shape[1], w["seizure_stride_s"])]
        NS += [data[:, i * n:(i + 1) * n] for i in idx if (i + 1) * n <= data.shape[1]]
        print(f"    {edf.name}: {len(sz)} seizures")

    if not SZ:
        raise SystemExit(f"{patient}: no seizure windows, check its annotations")
    SZ, NS = np.stack(SZ).astype(np.float32), np.stack(NS).astype(np.float32)
    np.save(cache_dir / f"{patient}_sz.npy", SZ)
    np.save(cache_dir / f"{patient}_ns.npy", NS)
    print(f"  {patient}: {len(SZ)} seizure | {len(NS)} non-seizure windows (from {n_cand} candidates) "
          f"| {(SZ.nbytes + NS.nbytes) / 1e9:.2f} GB")


def main():
    cfg = load_config()
    w = cfg["windows"]
    cfg["cache_dir"].mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(w["seed"])
    for pt in PATIENTS:
        print(f"\n=== {pt} ===")
        build_patient(cfg["siena_dir"], pt, cfg["cache_dir"], w, rng)
    print(f"\nSaved to {cfg['cache_dir']}")


if __name__ == "__main__":
    main()