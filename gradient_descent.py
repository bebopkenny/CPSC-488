import pandas as pd
import numpy as np
from typeguard import typechecked

# Add your imports here

def _batch_iter(X, y, batch_size, shuffle=True, rng=None):
    n = X.shape[0]
    idx = np.arange(n)
    if shuffle:
        rng = np.random.default_rng() if rng is None else rng
        rng.shuffle(idx)
    for start in range(0, n, batch_size):
        j = idx[start:start+batch_size]
        yield X[j], y[j]

class GradientDescent:
    @typechecked
    def __init__(self, learning_rate: float=0.01, n_iterations: int=2000, batch_size: int=32, l2: float = 0.0, seed: int | None = 42) -> None:
        self.lr = learning_rate
        self.n_iter = n_iterations
        self.batch = batch_size
        self.l2 = l2
        self.rng = np.random.default_rng(seed)
        self.weights: np.ndarray | None = None
        
    @typechecked
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fits the linear model to the training data using mini-batch Gradient Descent.

        Args:
            X (np.ndarray): The input features for training.
            y (np.ndarray): The target variable for training.
        """
        # raise NotImplementedError()
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1,1)
        if not np.any(np.all(np.isclose(X, 1.0), axis=0)):
            X_aug = np.hstack([np.ones((X.shape[0],1)), X])
        else:
            X_aug = X
        n, d = X_aug.shape
        self.weights = self.rng.normal(0, 1/np.sqrt(d), size=(d,1))
        for _ in range(self.n_iter):
            for Xb, yb in _batch_iter(X_aug, y, self.batch, shuffle=True, rng=self.rng):
                preds = Xb @ self.weights
                err = preds - yb
                grad = (Xb.T @ err) / Xb.shape[0]
                if self.l2 > 0:
                    grad += self.l2 * self.weights
                self.weights -= self.lr * grad

    @typechecked
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts target values for new data using the trained linear model.

        Args:
            X (np.ndarray): The input features for prediction.

        Returns:
            np.ndarray: The predicted target values.
        """
        # raise NotImplementedError()
    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("Model not fit yet.")
        X = np.asarray(X, dtype=float)
        if not np.any(np.all(np.isclose(X, 1.0), axis=0)):
            X_aug = np.hstack([np.ones((X.shape[0],1)), X])
        else:
            X_aug = X
        return (X_aug @ self.weights).ravel()
    
