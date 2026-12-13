import sys, os
from argparse import Namespace
import numpy as np, mne, torch
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'upstream', 'EEGMamba'))  # the authors' modules (models, utils)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'shared'))  # shared utils
import szcore_utils

# Training channels in training order (CHB-MIT bipolar montage)
TRAIN_NAMES = ['FP1-F7', 'F7-T7', 'T7-P7', 'P7-O1', 'FP2-F8', 'F8-T8', 'T8-P8', 'P8-O2',
               'FP1-F3', 'F3-C3', 'C3-P3', 'P3-O1', 'FP2-F4', 'F4-C4', 'C4-P4', 'P4-O2']

FS = 256  # frequency of raw TRAINING data (before preprocessing), in Hz
WINDOW_S = 10  # window/segment duration, in sec
MODEL_FS_SAMPLES = 2000  # measurements per window after resampling (= 200 Hz)
SCALE = 100.0  # rescaling factor

MODEL_MODULE = 'models.model_for_chb_deterministic'  # model
BATCH_SIZE = 64  # number of windows/segments per batch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(path):
    """ Load fine-tuned model. """
    import importlib
    # only need to pass params needed for inference
    # match default dropout and classifier used for fine-tuning
    params = Namespace(dropout=0.1, classifier='all_patch_reps',
                       use_pretrained_weights=False)  # fine-tuned state_dict already incorporates pre-trained weights
    model = importlib.import_module(MODEL_MODULE).Model(params)
    # load the fine-tuned model
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = {k.replace('module.', '', 1): v for k, v in state.items()}
    # strict=True to error on missing or unexpected state_dict keys
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


def predict_probs(edf, model):
    """ Inference step:
        Converts input test data from BIDS EEG dataset into format expected by the fine-tuned model. Then uses model 
        to score each test data segment for seizure activity. Sigmoid converts logits to probabilities.
        Returns segment start times (s), probability per segment, and recording info for one .edf file.
    """
    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)  # raw is TEST EEG recording data from EDF file
    info = szcore_utils.recording_info(raw)  # get TEST recording duration and start
    if raw.info['sfreq'] != FS:
        raw.resample(FS, verbose=False)  # resample test data frequency if it does not match training
    # accord TEST data montage (bipolar/unipolar and channel order) with that of TRAINING data.
    # sig is TEST data, shape (n_channels (16), n_measurements), in microvolts.
    sig = szcore_utils.load_bipolar(raw, TRAIN_NAMES)
    n = sig.shape[1] // (FS * WINDOW_S)  # number of windows/segments (full ones only, as in training)
    if n == 0:
        return np.zeros(0), np.zeros(0), info
    # transform input data into the format the model expects.
    # cut into windows: reshape + transpose to (n, 16, 2560), where n is number of windows, 
    # 16 is number of channels, 2560 is number of measurements per channel per window.
    X = sig[:, :n * FS * WINDOW_S].reshape(16, n, FS * WINDOW_S).transpose(1, 0, 2)
    X = signal.resample(X, MODEL_FS_SAMPLES, axis=2)  # FFT resample to 200 Hz, as in training
    # rescale measurements and reshape to (n, 16, 10, 200), where n is number of windows, 
    # 16 is number of channels, 10 is window duration, and 200 is frequency after resampling.
    X = (X.reshape(n, 16, WINDOW_S, 200) / SCALE).astype(np.float32)
    probs = []
    with torch.no_grad():
        # loop over test data batches
        for i in range(0, n, BATCH_SIZE):
            # generate predictions based on transformed input data
            out = model(torch.from_numpy(X[i:i + BATCH_SIZE]).to(DEVICE))
             # Model returns one logit per window, shape (B,). Use sigmoid to transform logit to probability.
            probs.append(torch.sigmoid(out).cpu().numpy())
    return np.arange(n) * WINDOW_S, np.concatenate(probs), info


if __name__ == '__main__':
    # root is directory containing test dataset
    root, out, model = sys.argv[1], sys.argv[2], load_model(sys.argv[3])
    thresholds = [float(t) for t in (sys.argv[4] if len(sys.argv) > 4 else '0.5').split(',')]
    # loop over each EEG recording in test dataset
    for edf, rel in szcore_utils.iter_recordings(root):
        starts, probs, info = predict_probs(edf, model)
        for t in thresholds:
            path = szcore_utils.output_path(out, rel, t if len(thresholds) > 1 else None)
            # pass windows and prediction to generate output prediction TSV
            szcore_utils.write_tsv(path, starts, (probs > t).astype(int), WINDOW_S, info)
        print(rel)
