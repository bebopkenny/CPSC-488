import numpy as np
from typeguard import typechecked

# Add your own imports here

class LeastSquares:
    @typechecked
    def __init__(self) -> None:
        self.weights = None
    @typechecked
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Fits the linear model to the training data using the least squares method.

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
        XtX = X_aug.T @ X_aug
        reg = 1e-8 * np.eye(XtX.shape[0])
        self.weights = np.linalg.solve(XtX + reg, X_aug.T @ y)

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
        if self.weights is None:
            raise RuntimeError("Model not fit yet.")
        X = np.asarray(X, dtype=float)
        if not np.any(np.all(np.isclose(X, 1.0), axis=0)):
            X_aug = np.hstack([np.ones((X.shape[0],1)), X])
        else:
            X_aug = X
        return (X_aug @ self.weights).ravel()