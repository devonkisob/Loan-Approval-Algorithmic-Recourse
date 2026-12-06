"""The two approval models, stored as plain weight arrays so they can be written into a MIP

Both act on the standardized input Z from FeatureMap and expose logit(Z):
    f(x) = +1 (approve) if logit >= 0, else -1 (deny).

    LogisticModel:  logit = w . z + b                     -> approval region is a half-space
    ReLUNet:        h_0 = z,  h_l = max(0, W_l h_{l-1} + b_l),  logit = w_out . h_L + b_out -> approval region is a union of polyhedra (non-convex)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier


def _predict(logit):
    return np.where(logit >= 0, 1, -1)


@dataclass
class LogisticModel:
    w: np.ndarray
    b: float
    metrics: dict = field(default_factory=dict)

    def logit(self, Z):
        return np.asarray(Z) @ self.w + self.b

    def predict(self, Z):
        return _predict(self.logit(Z))


@dataclass
class ReLUNet:
    weights: list[np.ndarray]          # W_l with shape (n_in, n_out), last one is the output layer
    biases: list[np.ndarray]
    metrics: dict = field(default_factory=dict)

    @property
    def hidden_sizes(self):
        return [W.shape[1] for W in self.weights[:-1]]

    def logit(self, Z):
        h = np.asarray(Z)
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            h = np.maximum(0.0, h @ W + b)
        return (h @ self.weights[-1] + self.biases[-1]).ravel()

    def predict(self, Z):
        return _predict(self.logit(Z))


def evaluate(model, Z, y) -> dict:
    s = model.logit(Z)
    return {"accuracy": float(accuracy_score(y, s >= 0)),
            "auc": float(roc_auc_score(y, s)),
            "denial_rate": float(np.mean(s < 0))}


def train_logistic(Z, y, C: float = 1.0) -> LogisticModel:
    lr = LogisticRegression(C=C, max_iter=5000).fit(Z, y)
    model = LogisticModel(lr.coef_.ravel().copy(), float(lr.intercept_[0]))
    assert np.allclose(model.logit(Z[:500]), lr.decision_function(Z[:500]))
    return model


def train_relu_net(Z, y, hidden=(16, 8), alpha: float = 1e-2, seed: int = 0) -> ReLUNet:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", alpha=alpha,
                            max_iter=500, early_stopping=True, random_state=seed).fit(Z, y)
    model = ReLUNet([W.copy() for W in mlp.coefs_], [b.copy() for b in mlp.intercepts_])
    p = 1.0 / (1.0 + np.exp(-model.logit(Z[:500])))
    assert np.allclose(p, mlp.predict_proba(Z[:500])[:, 1])
    model.metrics["epochs"] = int(mlp.n_iter_)
    return model
