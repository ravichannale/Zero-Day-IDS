"""
Detection and Analysis Models (Report Sections 1.5.5, 1.6.2, 3.2, 3.3.4, 3.3.5).

Implements the hybrid detection suite:
  Supervised Classifiers (trained on Benign + Known attacks only):
    - RandomForestClassifier
    - Support Vector Machine (RBF SVM with probability output)
    - XGBoost Classifier
  Unsupervised Anomaly Detectors (trained STRICTLY on Benign traffic):
    - IsolationForest
    - Neural Autoencoder (symmetric bottleneck MLP trained to reconstruct normal flows;
      high MSE reconstruction error indicates anomalous / potential zero-day behavior)
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVC
from xgboost import XGBClassifier

from config import RANDOM_STATE


class NeuralAutoencoder:
    """
    Symmetric bottleneck neural autoencoder using scikit-learn MLPRegressor.
    Trained strictly on benign traffic; anomalies produce elevated reconstruction MSE.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (16, 8, 4, 8, 16),
        max_iter: int = 80,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.random_state = random_state
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=128,
            learning_rate_init=2e-3,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=8,
            random_state=random_state,
        )
        self.loss_curve_: list[float] = []

    def fit(self, X_benign: np.ndarray) -> "NeuralAutoencoder":
        self.model.fit(X_benign, X_benign)
        self.loss_curve_ = [float(v) for v in self.model.loss_curve_]
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Return per-sample Mean Squared Error between input flow and reconstruction."""
        recon = self.reconstruct(X)
        return np.mean((X - recon) ** 2, axis=1)


def build_supervised_models(random_state: int = RANDOM_STATE) -> dict[str, object]:
    """Create the three supervised classifiers referenced in the report."""
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_split=4,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "SVM": SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def build_anomaly_models(random_state: int = RANDOM_STATE) -> tuple[IsolationForest, NeuralAutoencoder]:
    """Create the two unsupervised anomaly detectors referenced in the report."""
    iforest = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination=0.03,
        random_state=random_state,
        n_jobs=-1,
    )
    autoencoder = NeuralAutoencoder(
        hidden_layer_sizes=(16, 8, 4, 8, 16),
        max_iter=80,
        random_state=random_state,
    )
    return iforest, autoencoder
