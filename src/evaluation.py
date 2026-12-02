from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, recall_score


def expected_calibration_error(y_true, probabilities, bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = (predicted == y_true).astype(float)
    error = 0.0
    for low, high in zip(np.linspace(0, 1, bins, endpoint=False), np.linspace(0, 1, bins + 1)[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


def scam_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_scam": float(recall_score(y_true, y_pred, labels=["scam"], average="macro", zero_division=0)),
    }
