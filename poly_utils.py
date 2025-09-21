# poly_utils.py
import numpy as np
from itertools import combinations_with_replacement

def polynomial_features(X: np.ndarray, degree: int, include_bias: bool = True) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    n, d = X.shape
    cols = [np.ones((n, 1), dtype=float)] if include_bias else []
    if degree >= 1:
        cols.append(X)
    for deg in range(2, degree + 1):
        for idxs in combinations_with_replacement(range(d), deg):
            col = np.prod(X[:, idxs], axis=1, dtype=float).reshape(n, 1)
            cols.append(col)
    return np.hstack(cols) if cols else np.empty((n, 0), dtype=float)
