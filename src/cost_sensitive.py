from __future__ import annotations

import numpy as np


def bayes_threshold(false_negative_cost: float, false_positive_cost: float) -> float:
    """Ngưỡng xác suất scam tối thiểu để cảnh báo theo chi phí nhị phân."""
    if false_negative_cost <= 0 or false_positive_cost <= 0:
        raise ValueError("Chi phí phải dương")
    return false_positive_cost / (false_negative_cost + false_positive_cost)


def predict_with_threshold(probabilities, threshold: float = 0.5):
    probabilities = np.asarray(probabilities)
    return (probabilities >= threshold).astype(int)
