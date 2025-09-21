import pandas as pd
import numpy as np
import time
import torch as t
from typeguard import typechecked
# Add your own imports here

from pathlib import Path
from typing import Tuple
from poly_utils import polynomial_features
from least_square import LeastSquares
from gradient_descent import GradientDescent
from mlp import MLP, train_mlp
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn



def _rmse(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return float(np.sqrt(np.mean((y_true - y_pred)**2)))

def _r2(y_true, y_pred):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    return float(1 - ss_res/ss_tot) if ss_tot != 0 else float("nan")


@typechecked
def preprocess(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocesses the input data by splitting it into training and testing sets
    and scaling the features. Optionally converts data to PyTorch tensors.

    Args:
        X (np.ndarray): The input features as a NumPy array.
        y (np.ndarray): The target variable as a NumPy array.
        to_tensor (bool): If True, convert the processed data to PyTorch tensors.

    Returns:
        tuple: A tuple containing the processed data. The exact contents depend on `to_tensor`:
            - If to_tensor is False: (X_train_scaled, X_test_scaled, y_train, y_test)
            - If to_tensor is True: (X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor)
    """
    # raise NotImplementedError()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n = X.shape[0]
    idx = np.random.default_rng(42).permutation(n)
    X = X[idx]; y = y[idx]
    split = int(0.8 * n)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0); sigma[sigma==0]=1.0
    X_train = (X_train - mu) / sigma
    X_test = (X_test - mu) / sigma
    return X_train, X_test, y_train, y_test

@typechecked
def add_polynomial_features(x: np.ndarray, order: int) -> np.ndarray:
    """
    Adds polynomial features to the input array X up to the specified order.

    Args:
        x (np.ndarray): The input numpy array of features. Each column represents a feature.
        order (int): The maximum degree of the polynomial features to add.

    Returns:
        np.ndarray: A new numpy array with the original features and the added
                    polynomial features
    """
    # raise NotImplementedError()
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n = X.shape[0]
    idx = np.random.default_rng(42).permutation(n)
    X = X[idx]; y = y[idx]
    split = int(0.8 * n)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0); sigma[sigma==0]=1.0
    X_train = (X_train - mu) / sigma
    X_test = (X_test - mu) / sigma
    return X_train, X_test, y_train, y_test

def run_tests() -> None:
    """
    Executes a comprehensive evaluation of Least Squares, Gradient Descent, and MLP models
    on the 'GasProperties.csv' dataset. It assesses model performance across different
    polynomial degrees for feature engineering.

    The evaluation process includes:
    - Data loading and optional subsampling.
    - Iterating through polynomial degrees (1 to 5) to observe their impact on model performance.
    - Training and evaluating Least Squares, Gradient Descent, and MLP models.
    - Calculating Root Mean Squared Error (RMSE) and R-squared (R^2) for both training
      and testing datasets.
    - Recording and displaying training times for each model.
    """
    # raise NotImplementedError()
    X, y = _load_dataset()
    X_train, X_test, y_train, y_test = preprocess(X, y)

    degrees = [1,2,3,4,5]
    rows = []

    for d in degrees:
        Phi_tr = polynomial_features(X_train, degree=d, include_bias=False)
        Phi_te = polynomial_features(X_test,  degree=d, include_bias=False)

        ls = LeastSquares()
        t0 = time.time()
        ls.fit(Phi_tr, y_train)
        t_ls = time.time() - t0
        yhat_tr = ls.predict(Phi_tr)
        yhat_te = ls.predict(Phi_te)
        rows.append({
            "Method": "LeastSquares",
            "Degree": d,
            "Train_RMSE": _rmse(y_train, yhat_tr),
            "Train_R2": _r2(y_train, yhat_tr),
            "Train_Time_s": t_ls,
            "Test_RMSE": _rmse(y_test, yhat_te),
            "Test_R2": _r2(y_test, yhat_te),
        })

        gd = GradientDescent(learning_rate=0.01, n_iterations=1500, batch_size=64, l2=1e-6)
        t0 = time.time()
        gd.fit(Phi_tr, y_train)
        t_gd = time.time() - t0
        yhat_tr = gd.predict(Phi_tr)
        yhat_te = gd.predict(Phi_te)
        rows.append({
            "Method": "GradientDescent",
            "Degree": d,
            "Train_RMSE": _rmse(y_train, yhat_tr),
            "Train_R2": _r2(y_train, yhat_tr),
            "Train_Time_s": t_gd,
            "Test_RMSE": _rmse(y_test, yhat_te),
            "Test_R2": _r2(y_test, yhat_te),
        })

        Xtr_t = t.tensor(Phi_tr, dtype=t.float32)
        ytr_t = t.tensor(y_train.reshape(-1,1), dtype=t.float32)
        Xte_t = t.tensor(Phi_te, dtype=t.float32)
        dataset = TensorDataset(Xtr_t, ytr_t)
        loader = DataLoader(dataset, batch_size=128, shuffle=True)
        input_dim = Phi_tr.shape[1]
        model = MLP(input_dim=input_dim, hidden_dims=[128,64])
        device = "cuda" if t.cuda.is_available() else "cpu"
        criterion = nn.MSELoss()
        optimizer = t.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
        t0 = time.time()
        model = train_mlp(model, loader, criterion, optimizer, num_epochs=100, device=device)
        t_mlp = time.time() - t0
        model.eval()
        with t.no_grad():
            yhat_tr = model(Xtr_t.to(device)).cpu().numpy().ravel()
            yhat_te = model(Xte_t.to(device)).cpu().numpy().ravel()
        rows.append({
            "Method": "MLP",
            "Degree": d,
            "Train_RMSE": _rmse(y_train, yhat_tr),
            "Train_R2": _r2(y_train, yhat_tr),
            "Train_Time_s": t_mlp,
            "Test_RMSE": _rmse(y_test, yhat_te),
            "Test_R2": _r2(y_test, yhat_te),
        })

    df = pd.DataFrame(rows, columns=["Method","Degree","Train_RMSE","Train_R2","Train_Time_s","Test_RMSE","Test_R2"])
    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(df.to_string(index=False))
    df.to_csv("results_table.csv", index=False)
    print("\nSaved results to results_table.csv")


if __name__ == "__main__":
    run_tests()
