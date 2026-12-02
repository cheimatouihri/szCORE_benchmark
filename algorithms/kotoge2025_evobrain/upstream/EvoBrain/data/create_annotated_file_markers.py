""" Segment resampled EEG recordings into fixed-length "clips," label each segment
    seizure (1) / no seizure (0) based on the BIDS events.tsv, split segment by subject
    into train/validation/test sets, and write the marker files required by the dataloader.
"""

import os, sys, argparse, h5py, random, collections

sys.path.append(os.getcwd())
from data.constants_modified import FREQUENCY
from data.data_utils_modified import getSeizureTimes


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--resampled_dir", required=True)
    p.add_argument("--bids_dir", required=True)
    p.add_argument("--clip_len", type=int, default=12)
    p.add_argument("--out_dir", default="data/file_markers_detection_modified")
    p.add_argument("--test_frac", type=float, default=0.15)
    p.add_argument("--dev_frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--overwrite", action="store_true", help="Regenerate marker files even if they already exist.")
    return p.parse_args()


def marker_paths(out_dir, clip_len):
    return [os.path.join(out_dir, f"{split}Set_seq2seq_{clip_len}s_{kind}.txt")
            for split in ["train", "dev", "test"] for kind in ["sz", "nosz"]]


def label_clips(resampled_dir, bids_dir, clip_len):
    """Return rows of [clip_name, label, subject] for every complete clip."""
    # basename -> full edf path (events.tsv sits next to it)
    edf_paths = {}
    for path, _, files in os.walk(bids_dir):
        for n in files:
            if n.endswith(".edf"):
                edf_paths[n[:-4]] = os.path.join(path, n)

    rows = []
    for h5_name in sorted(os.listdir(resampled_dir)):
        if not h5_name.endswith(".h5"):
            continue
        base = h5_name[:-3]
        with h5py.File(os.path.join(resampled_dir, h5_name), "r") as f:
            n_samples = f["resampled_signal"].shape[1]
        seizure_times = getSeizureTimes(edf_paths[base])
        n_clips = n_samples // (FREQUENCY * clip_len)
        subject = base.split("_")[0]
        for idx in range(n_clips):
            start, end = idx * clip_len, (idx + 1) * clip_len
            label = 0
            for s, e in seizure_times:
                if not ((end < s) or (start > e)):
                    label = 1
                    break
            rows.append([f"{base}.edf_{idx}.h5", label, subject])
    return rows


def assign_splits(subjects, test_frac, dev_frac, seed):
    subjects = sorted(subjects)
    random.Random(seed).shuffle(subjects)
    n_test = max(1, round(len(subjects) * test_frac))
    n_dev = max(1, round(len(subjects) * dev_frac))
    split_of = {}
    for i, s in enumerate(subjects):
        split_of[s] = "test" if i < n_test else "dev" if i < n_test + n_dev else "train"
    return split_of


def main():
    args = parse_args()
    existing = [p for p in marker_paths(args.out_dir, args.clip_len) if os.path.exists(p)]
    if existing and not args.overwrite:
        print("Marker files already exist, not overwriting:\n  " + "\n  ".join(existing)
                 + "\nRerun with --overwrite to regenerate them.")
        return

    rows = label_clips(args.resampled_dir, args.bids_dir, args.clip_len)

    n_sz = sum(r[1] for r in rows)
    print(f"{len(rows)} clips, {n_sz} seizure ({100 * n_sz / len(rows):.1f}%)")

    split_of = assign_splits({r[2] for r in rows}, args.test_frac, args.dev_frac, args.seed)

    out = collections.defaultdict(list)
    for name, label, subj in rows:
        kind = "sz" if label == 1 else "nosz"
        out[(split_of[subj], kind)].append(f"{name},{label}")

    os.makedirs(args.out_dir, exist_ok=True)
    for split in ["train", "dev", "test"]:
        for kind in ["sz", "nosz"]:
            out_filename = f"{split}Set_seq2seq_{args.clip_len}s_{kind}.txt"
            path = os.path.join(args.out_dir, out_filename)
            lines = out[(split, kind)]
            with open(path, "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            print(path, len(lines))

    print({s: [k for k, v in split_of.items() if v == s] for s in ["train", "dev", "test"]})
    print("DONE creating annotated file markers.")


if __name__ == "__main__":
    main()
