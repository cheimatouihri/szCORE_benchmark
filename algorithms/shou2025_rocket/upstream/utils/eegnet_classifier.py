# NOT FROM THE AUTHORS: their EEGNet training code was not published. The network is their utils/EEGModels.EEGNet
# with the paper's hyperparameters (Appendix A); training follows the arl-eegmodels example (Adam, categorical
# cross-entropy, batch 16), without its validation checkpointing (no validation set given).
# Input: each window and channel z-scored. The example's raw signals x 1000 do not work here: amplitudes vary ~100x
# between windows, so BatchNorm's stored statistics differ from those seen in training and the trained model then
# predicts almost no seizures (on its own training windows too).
import numpy as np
import tensorflow as tf
from utils.EEGModels import EEGNet


def zscore(X):
    X = np.asarray(X, np.float32)
    return ((X - X.mean(-1, keepdims=True)) / (X.std(-1, keepdims=True) + 1e-8))[..., None]


class EEGNetClassifier:
    def __init__(self, epochs=100, batch_size=16, **params):
        self.epochs, self.batch_size = epochs, batch_size
        self.params = dict(nb_classes=2, dropoutRate=0.01, kernLength=64, F1=8, D=2, F2=16, dropoutType='Dropout') | params

    def fit(self, X, y):
        self.params.update(Chans=X.shape[1], Samples=X.shape[2])
        self.model = EEGNet(**self.params)
        self.model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        self.model.fit(zscore(X), tf.keras.utils.to_categorical(y, 2), batch_size=self.batch_size, epochs=self.epochs, verbose=2)
        return self

    def predict(self, X):
        return self.model.predict(zscore(X), verbose=0).argmax(1)

    def __getstate__(self):  # picklable with joblib like the other models: store weights, rebuild on load
        state = self.__dict__.copy()
        state['model'] = self.model.get_weights()
        return state

    def __setstate__(self, state):
        weights = state.pop('model')
        self.__dict__.update(state)
        self.model = EEGNet(**self.params)
        self.model.set_weights(weights)
