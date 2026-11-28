# NOT FROM THE AUTHORS: their EEGNet training code was not published. The network is their utils/EEGModels.EEGNet
# with the paper's hyperparameters (Appendix A); training follows the arl-eegmodels example (Adam, categorical
# cross-entropy, batch 16, signals in V scaled x1000), without its validation checkpointing (no validation set given).
import numpy as np
import tensorflow as tf
from utils.EEGModels import EEGNet


class EEGNetClassifier:
    def __init__(self, epochs=100, batch_size=16, scale=1000, **params):
        self.epochs, self.batch_size, self.scale = epochs, batch_size, scale
        self.params = dict(nb_classes=2, dropoutRate=0.01, kernLength=64, F1=8, D=2, F2=16, dropoutType='Dropout') | params

    def fit(self, X, y):
        self.params.update(Chans=X.shape[1], Samples=X.shape[2])
        self.model = EEGNet(**self.params)
        self.model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        self.model.fit(X[..., None] * self.scale, tf.keras.utils.to_categorical(y, 2), batch_size=self.batch_size, epochs=self.epochs, verbose=2)
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X)[..., None] * self.scale, verbose=0).argmax(1)

    def __getstate__(self):  # picklable with joblib like the other models: store weights, rebuild on load
        state = self.__dict__.copy()
        state['model'] = self.model.get_weights()
        return state

    def __setstate__(self, state):
        weights = state.pop('model')
        self.__dict__.update(state)
        self.model = EEGNet(**self.params)
        self.model.set_weights(weights)
