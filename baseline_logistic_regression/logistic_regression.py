import os, sys
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
import argparse


MAX_ITERS = 100
NUM_CHANNELS = 16
FREQ = 256
SEGMENT_DUR = 10  # in seconds


def parse_args():
    parser = argparse.ArgumentParser(
        description=("Run basic logistic regression model on preprocessed EEG files.")
    )
    parser.add_argument("-i", "--in_dir", required=True, help="Path to directory containing input .pkl files.")
    args = parser.parse_args()
    return args


def logistic_regression(tx, y):
    """ Runs scikit-learn's logistic regression. Returns model and seizure detection predictions as probabilities. """
    logreg = LogisticRegression(solver="lbfgs", max_iter=MAX_ITERS)
    logreg.fit(tx, y)
    
    # prediction probabilities
    pred_probs = logreg.predict_proba(tx)[:, 1]
    return logreg, pred_probs


def logreg_evaluate(lr, tx, y):
    """ Evaluate logistic regression model and output metrics. """
    y_pred = lr.predict(tx)

    print(confusion_matrix(y, y_pred))
    print(classification_report(y, y_pred, digits=3))

    sensitivity = recall_score(y, y_pred)       # TP / (TP + FN)
    precision   = precision_score(y, y_pred)    # TP / (TP + FP)
    f1          = f1_score(y, y_pred)
    print(f"Sensitivity: {sensitivity}\tPrecision: {precision}\tF1 score: {f1}")


def main():
    args = parse_args()
    data_dir = args.in_dir

    pkl_files = os.listdir(data_dir)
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

    # FIXME not using test data yet, only training data

    # logistic regression using scikit-learn
    model, pred_probs = logistic_regression(tx, y)
    print(f"Predictions shape: {pred_probs.shape}")
    logreg_evaluate(model, tx, y)


if __name__ == "__main__":
    main()
