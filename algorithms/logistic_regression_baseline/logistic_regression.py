# Deliberately very simple logistic regression model for seizure detection baseline model.
# Trained on CHB-MIT dataset (BIDS format).
# Preprocessing approach inspired by EEGMamba: 
# @article{wang2025eegmamba,
#   title={EEGMamba: An EEG foundation model with Mamba},
#   author={Wang, Jiquan and Zhao, Sha and Luo, Zhiling and Zhou, Yangxuan and Li, Shijian and Pan, Gang},
#   journal={Neural Networks},
#   pages={107816},
#   year={2025},
#   publisher={Elsevier}
# }
# @inproceedings{wang2025cbramod,
#     title={{CB}raMod: A Criss-Cross Brain Foundation Model for {EEG} Decoding},
#     author={Jiquan Wang and Sha Zhao and Zhiling Luo and Yangxuan Zhou and Haiteng Jiang and Shijian Li and Tao Li and Gang Pan},
#     booktitle={The Thirteenth International Conference on Learning Representations},
#     year={2025},
#     url={https://openreview.net/forum?id=NPNUHgHF2w}
# }


import os
import pickle
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score, precision_recall_curve
import argparse
from constants import *


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Run basic logistic regression model on preprocessed EEG files.")
    )
    parser.add_argument("-i", "--in_dir", required=True, help="Path to directory containing preprocessed .pkl files from EEG data.")
    parser.add_argument("-o", "--out_dir", required=True, help="Path to output directory to save model to.")
    args = parser.parse_args()
    return args


def make_model():
    """ Returns a fresh (unfitted) scaler + logistic regression pipeline. """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="lbfgs", 
            max_iter=MAX_ITERS, 
            class_weight="balanced"
        ),
    )


def logistic_regression(tx, y):
    """ Runs scikit-learn's logistic regression. Returns model and seizure detection predictions as probabilities. """
    logreg = make_model()
    logreg.fit(tx, y)
    # prediction probabilities
    pred_probs = logreg.predict_proba(tx)[:, 1]
    return logreg, pred_probs


def find_threshold(tx, y, groups):
    """ Subject-wise K-fold cross-validation: out-of-fold probabilities -> threshold that maximizes window-level F1. """
    oof_probs = cross_val_predict(
        make_model(), tx, y, groups=groups, cv=GroupKFold(n_splits=N_FOLDS), method="predict_proba"
    )[:, 1]
    # undo the background subsampling done in preprocess.py so precision reflects real prevalence
    weights = np.where(y == 1, 1.0, 1.0 / BACKGROUND_KEEP)
    precision, recall, thresholds = precision_recall_curve(y, oof_probs, sample_weight=weights)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = np.argmax(f1[:-1])  # the last precision/recall point has no threshold
    print(f"Best threshold: {thresholds[best]:.4f}\tPrecision: {precision[best]:.3f}\tSensitivity: {recall[best]:.3f}\tF1 score: {f1[best]:.3f}")
    return float(thresholds[best])


# def logreg_evaluate(lr, tx, y):
#     """ Evaluate logistic regression model and output metrics. """
#     y_pred = lr.predict(tx)

#     print(confusion_matrix(y, y_pred))
#     print(classification_report(y, y_pred, digits=3))

#     sensitivity = recall_score(y, y_pred)       # TP / (TP + FN)
#     precision   = precision_score(y, y_pred)    # TP / (TP + FP)
#     f1          = f1_score(y, y_pred)
#     print(f"Sensitivity: {sensitivity}\tPrecision: {precision}\tF1 score: {f1}")


def main():
    args = parse_args()
    data_dir = args.in_dir

    pkl_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".pkl"))
    n = len(pkl_files)
    d = NUM_CHANNELS * FREQ * SEGMENT_DUR
    tx = np.empty((n, d), dtype=np.float32)  # initialize empty data matrix
    y = np.empty(n, dtype=np.int64)  # initialize labels vector

    for i,f in enumerate(pkl_files):
        with open(os.path.join(data_dir, f), "rb") as fh:
            record = pickle.load(fh)
        # flatten X (NUM_CHANNELS x FREQ*SEGMENT_DUR matrix) to vector (row of tx)
        tx[i] = np.asarray(record["X"], dtype=np.float32).reshape(-1)
        y[i] = record["y"]
    
    print(tx.shape)
    print(y.shape)

    # choose the decision threshold with subject-wise K-fold cross-validation
    groups = np.array([f.split("_")[0] for f in pkl_files])  # subject id from file name, e.g. "sub-01"
    threshold = find_threshold(tx, y, groups)

    # logistic regression using scikit-learn
    model, pred_probs = logistic_regression(tx, y)
    print(f"Predictions shape: {pred_probs.shape}")
    # logreg_evaluate(model, tx, y)

    # output model so it can be loaded later to do prediction/evaluation
    os.makedirs(args.out_dir, exist_ok=True)
    model_path = os.path.join(args.out_dir, "logreg_chbmit.joblib")
    joblib.dump(
        {"model": model, "channels": CHANNELS, "fs": FREQ, "window_s": SEGMENT_DUR, "threshold": threshold},
        model_path,
    )
    print(f"Saved model with threshold {threshold:.4f} to {model_path}")

    # Evaluation approach follows the SzCORE framework: 
    # Train on one dataset (CHB-MIT), test on all other datasets in the benchmark.


if __name__ == "__main__":
    main()