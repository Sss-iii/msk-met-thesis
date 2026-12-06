"""TabNet as a scikit-learn estimator with an internal early-stopping set.

No lecture covers TabNet; this wrapper is own code.
- n_a is tied to n_d (grid tunes n_d = n_a).
- The early-stopping set is 20 % of the data passed to fit(), stratified on the
  outcome; it is never a validation or test fold (Lecture 1 cell 29). During
  tuning fit() receives an inner training fold; at the refit the outer training fold.
- All other TabNet settings stay at the package defaults (read with code in 02_rq1_models.py).
"""
import contextlib
import io
import warnings

import numpy as np
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


def _dense32(X):
    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    return X.astype(np.float32)


class TabNetES(ClassifierMixin, BaseEstimator):
    def __init__(self, n_d=8, lr=0.02, max_epochs=200, patience=10, es_size=0.2, random_state=0):
        self.n_d = n_d
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.es_size = es_size
        self.random_state = random_state

    def fit(self, X, y):
        torch.set_num_threads(1)                      # GridSearchCV already runs fits in parallel
        X, y = _dense32(X), np.asarray(y).astype(int)
        X_tr, X_es, y_tr, y_es = train_test_split(X, y, test_size=self.es_size, stratify=y,
                                                  random_state=self.random_state)
        self.model_ = TabNetClassifier(n_d=self.n_d, n_a=self.n_d, optimizer_params={"lr": self.lr},
                                       seed=self.random_state, verbose=0, device_name="cpu")
        # console messages only (device, early stop, best weights restored); the epochs are kept below
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", UserWarning)
            self.model_.fit(X_tr, y_tr, eval_set=[(X_es, y_es)],
                            max_epochs=self.max_epochs, patience=self.patience)
        self.classes_ = np.unique(y)
        self.n_epochs_ = len(self.model_.history["loss"])
        self.best_epoch_ = self.model_.best_epoch
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(_dense32(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
