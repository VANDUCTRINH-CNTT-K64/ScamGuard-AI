from __future__ import annotations

import numpy as np


class BinaryLogisticIRLS:
    """Logistic regression nhị phân tối giản bằng Newton/IRLS."""

    def __init__(self, l2: float = 1.0, max_iter: int = 100, tol: float = 1e-6):
        self.l2, self.max_iter, self.tol = l2, max_iter, tol
        self.loss_history: list[float] = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.coef_ = np.zeros(X.shape[1])
        eye = np.eye(X.shape[1])
        for _ in range(self.max_iter):
            z = X @ self.coef_
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            grad = X.T @ (p - y) + self.l2 * self.coef_
            hessian = X.T @ (p * (1 - p))[:, None] * X + self.l2 * eye
            step = np.linalg.solve(hessian, grad)
            self.coef_ -= step
            loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) + self.l2 * np.sum(self.coef_ ** 2) / 2
            self.loss_history.append(float(loss))
            if np.linalg.norm(step) < self.tol:
                break
        return self

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(X) @ self.coef_, -30, 30)))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
