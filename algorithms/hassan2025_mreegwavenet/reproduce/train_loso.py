import gc
import importlib
import random
import sys
import numpy as np
from helpers import PATIENTS, RESULTS, build_model, load_config, run_patient, save_patient
import torch


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_fold(cfg, variant, test_pt, out):
    """Train on all patients except test_pt; returns the trained model (on CPU, eval mode)."""
    trainer = importlib.import_module("trainer" if variant["trainer"] == "upstream" else "trainer_reproduce")
    scale = float(variant["input_scale"])

    train_pts = [pt for pt in PATIENTS if pt != test_pt]
    train_sz = np.concatenate([np.load(cfg["cache_dir"] / f"{pt}_sz.npy") for pt in train_pts]) * scale
    train_ns = np.concatenate([np.load(cfg["cache_dir"] / f"{pt}_ns.npy") for pt in train_pts]) * scale
    print(f"Train on {len(train_pts)} patients: {len(train_sz)} seizure / {len(train_ns)} non-seizure windows "
          f"| {(train_sz.nbytes + train_ns.nbytes) / 1e9:.1f} GB | trainer: {trainer.__file__}")

    tr = trainer.Trainer(build_model(), class_ratio=cfg["class_ratio"], num_classes=2)
    tr.compile(learning_rate=cfg["lr"])
    tr.train(train_sz, train_ns, epochs=cfg["epochs"], batch_size=cfg["batch_size"], patience=cfg["patience"],
             tr_val_ratio=cfg["train_val_ratio"], directory=str(out / "model.pt"), loss_dir=str(out / "loss.csv"))
    model = tr.Model.cpu().eval()
    del train_sz, train_ns, tr
    gc.collect()
    return model


def main():
    cfg = load_config()
    if len(sys.argv) != 2 or sys.argv[1] not in cfg["variants"]:
        raise SystemExit(f"usage: python reproduce/train_loso.py <{'|'.join(cfg['variants'])}>")
    name = sys.argv[1]
    variant = cfg["variants"][name]

    for run in variant.get("runs", cfg["runs"]):
        for pt in cfg["patients"]:
            out = RESULTS / name / f"{pt}_run{run}"
            if (out / "results.json").exists():
                print(f"=== {name} {pt} run{run}: already done, skipped ===")
                continue
            print(f"\n=== {name} {pt} run{run} ===")
            out.mkdir(parents=True, exist_ok=True)
            set_seed(1000 * run + int(pt[2:]))

            model = train_fold(cfg, variant, pt, out)
            results, per_file = run_patient(cfg["siena_dir"], pt, model, float(variant["input_scale"]))
            save_patient(out, results, per_file)

    print(f"\nDone. Results in {RESULTS / name}")


if __name__ == "__main__":
    main()