"""Which Siena patients end up in train/val/test with the authors' split?

1. Applies the exact rule from upstream/preprocessing/Siena/json_generate.py (lines 99-108)
   to the patient folders that preprocessing created.
2. If the split JSONs already exist, counts windows per patient and label in each,
   so you see what the code actually produced, not just what the rule predicts.

usage:  python reproduce/check_split.py      (needs SIENA_OUT set, as for run_all.sh)
"""
import json
import os
import re
from collections import Counter

out = os.environ["SIENA_OUT"]
seg_dir = os.path.join(out, "processed_segments")
json_dir = os.path.join(out, "cross_subject_json")

# 1. the authors' rule, copied from json_generate.py
folders = sorted(f for f in os.listdir(seg_dir)
                 if f.startswith("PN") and os.path.isdir(os.path.join(seg_dir, f)))
train_val = [f for f in folders if int(f[2:]) <= 12]       # line 107
test = [f for f in folders if int(f[2:]) > 12]             # line 108
print("Patient folders found :", folders)
print("Rule -> train/val     :", train_val)
print("Rule -> test          :", test)
print("Paper (Appendix D.3)  : test = ['PN16', 'PN17']")
print("Same as the paper?    :", test == ["PN16", "PN17"])

# 2. what the JSONs actually contain
def patient_of(path):
    m = re.search(r"(PN\d+)", path)
    return m.group(1) if m else "?"

for split in ["train", "val", "test"]:
    path = os.path.join(json_dir, f"{split}.json")
    if not os.path.exists(path):
        print(f"\n{split}.json not found yet (run preprocessing first)")
        continue
    items = json.load(open(path))["subject_data"]          # format written by save_dataset()
    counts = Counter((it.get("subject_name") or patient_of(it["file"]), int(it["label"])) for it in items)
    print(f"\n{split}.json: {len(items)} windows")
    for pt in sorted({p for p, _ in counts}):
        print(f"  {pt}: {counts[(pt, 0)]:6d} label 0 | {counts[(pt, 1)]:5d} label 1")