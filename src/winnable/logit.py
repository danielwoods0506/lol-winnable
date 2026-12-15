"""Logistic regression (numpy only) with optional ridge penalty and match-clustered errors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


@dataclass(frozen=True)
class Fit:
    beta: np.ndarray  # intercept first
    cov: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.beta[0] + X @ self.beta[1:])


def fit_logit(X: np.ndarray, y: np.ndarray, penalty: np.ndarray | None = None,
              clusters: np.ndarray | None = None, max_iter: int = 50) -> Fit:
    """`penalty` is one L2 weight per column of X (the intercept is never penalised).

    With `clusters`, the covariance allows for rows of the same match being correlated.
    """
    A = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    y = np.asarray(y, dtype=float)
    ridge = np.zeros(A.shape[1])
    if penalty is not None:
        ridge[1:] = penalty
    beta = np.zeros(A.shape[1])
    for _ in range(max_iter):
        p = sigmoid(A @ beta)
        hessian = A.T @ (A * (p * (1 - p))[:, None]) + np.diag(ridge)
        step = np.linalg.solve(hessian, A.T @ (y - p) - ridge * beta)
        beta = beta + step
        if np.abs(step).max() < 1e-8:
            break
    else:
        raise RuntimeError("logistic regression did not converge")
    p = sigmoid(A @ beta)
    bread = np.linalg.inv(A.T @ (A * (p * (1 - p))[:, None]) + np.diag(ridge))
    if clusters is None:
        return Fit(beta, bread)
    _, code = np.unique(clusters, return_inverse=True)
    scores = np.zeros((code.max() + 1, A.shape[1]))
    np.add.at(scores, code, A * (y - p)[:, None])
    return Fit(beta, bread @ (scores.T @ scores) @ bread)


def fit_sparse(X: sp.spmatrix, y: np.ndarray, penalty: np.ndarray) -> np.ndarray:
    """Ridge logistic regression for thousands of mostly-zero columns. No intercept is added."""
    def loss(b):
        z = X @ b
        value = np.logaddexp(0, z).sum() - y @ z + 0.5 * (penalty * b * b).sum()
        return value, X.T @ (sigmoid(z) - y) + penalty * b

    fit = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 1000, "ftol": 1e-11})
    if not fit.success:
        raise RuntimeError(f"logistic regression did not converge: {fit.message}")
    return fit.x
