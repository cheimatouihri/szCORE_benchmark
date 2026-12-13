"""Stage 1: score the authors' released fine-tuned CSBrain model on their own test split.

No training. Uses the authors' model class and data loader from upstream/ unchanged, and the
same metric code as upstream/finetune_evaluator.py (sigmoid > 0.5, balanced accuracy,
trapezoidal AUC-PR, AUROC). Besides the score on the whole test set, it reports scores per
patient and for the paper's test set (PN16 + PN17), and saves every window's score.

usage (from algorithms/zhou2025_csbrain/):
    python reproduce/evaluate_released.py \
        --ckpt models/pth_downtasks/<siena checkpoint>.pth \
        --json_dir $SIENA_OUT/cross_subject_json
"""
import argparse
import json
import os
import sys
import numpy as np
import torch
from sklearn.metrics import auc, balanced_accuracy_score, confusion_matrix, precision_recall_curve, roc_auc_score

if not torch.cuda.is_available():
    torch.Tensor.cuda = lambda self, *args, **kwargs: self
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self
    print("[reproduce] no GPU: running on CPU")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "upstream"))     # authors' code @ 185aee5

from datasets import siena_dataset                           # noqa: E402  (upstream)
from models import model_for_siena                           # noqa: E402  (upstream)

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True, help="released Siena checkpoint from pth_downtasks/")
p.add_argument("--json_dir", required=True, help="folder with train/val/test.json from run_all.sh")
p.add_argument("--out", default=os.path.join(HERE, "..", "results", "released_siena.json"))
a = p.parse_args()


def metrics(y, s):
    """Exactly upstream/finetune_evaluator.py:get_metrics_for_binaryclass."""
    pred = (s > 0.5).astype(int)
    prec, rec, _ = precision_recall_curve(y, s, pos_label=1)
    return {
        "n_windows": int(len(y)), "n_seizure": int(y.sum()),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "auc_pr": float(auc(rec, prec)) if y.any() else None,
        "auroc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None,
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


# Same fields the authors' finetune_main.py passes to the model and loader.
params = argparse.Namespace(model="CSBrain", dropout=0.1, cuda=0, use_pretrained_weights=False,
                            datasets_dir=a.json_dir, batch_size=64, num_workers=8)
model = model_for_siena.Model(params)
state = torch.load(a.ckpt, map_location="cpu", weights_only=True)
model.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=True)
model = model.cuda().eval()

test_loader = siena_dataset.LoadDataset(params).get_data_loader()["test"]   # shuffle=False: JSON order
patients = np.array([d["subject_name"] for d in json.load(open(os.path.join(a.json_dir, "test.json")))["subject_data"]])

ys, ss = [], []
with torch.no_grad():
    for x, y in test_loader:
        ss.append(torch.sigmoid(model(x.cuda())).cpu().numpy())
        ys.append(y.numpy())
y, s = np.concatenate(ys).astype(int), np.concatenate(ss)
assert len(y) == len(patients)

res = {
    "checkpoint": os.path.basename(a.ckpt),
    "all_test_patients": metrics(y, s),
    "paper_test_PN16_PN17": metrics(y[np.isin(patients, ["PN16", "PN17"])], s[np.isin(patients, ["PN16", "PN17"])]),
    "per_patient": {pt: metrics(y[patients == pt], s[patients == pt]) for pt in sorted(set(patients))},
    "checkpoint_filename_scores": {"balanced_accuracy": 0.81153, "auc_pr": 0.47418, "auroc": 0.91149},
    "paper_table11_mean_5_seeds": {"balanced_accuracy": 0.7662, "auc_pr": 0.4871, "auroc": 0.9076},
}
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=2)
np.savez(a.out.replace(".json", "_scores.npz"), y=y, score=s, patient=patients)

fmt = lambda m: f"BAcc {m['balanced_accuracy']:.4f}  AUC-PR {m['auc_pr'] or float('nan'):.4f}  AUROC {m['auroc'] or float('nan'):.4f}  ({m['n_seizure']}/{m['n_windows']} seizure)"
print("all test patients :", fmt(res["all_test_patients"]))
print("PN16 + PN17 only  :", fmt(res["paper_test_PN16_PN17"]))
for pt, m in res["per_patient"].items():
    print(f"  {pt}            :", fmt(m))
print("checkpoint name   : BAcc 0.8115  AUC-PR 0.4742  AUROC 0.9115")