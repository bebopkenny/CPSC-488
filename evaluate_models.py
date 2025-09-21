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
from mlp import MLP, setup_model, train_model
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn


# Utility metrics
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
    X = X[idx]
    y = y[idx]

    split = int(0.8 * n)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    mu = X_train.mean(axis=0)
    sigma = X_train.std(axis=0)
    sigma[sigma == 0.0] = 1.0  # avoid divide by zero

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
    from itertools import combinations_with_replacement

    X = np.asarray(x, dtype=float)
    n, d = X.shape

    # Start with degree-1 features (the original X)
    cols = [X]

    # For degrees >= 2, generate interaction terms using combinations with replacement
    for deg in range(2, order + 1):
        for idxs in combinations_with_replacement(range(d), deg):
            col = np.prod(X[:, idxs], axis=1, dtype=float).reshape(n, 1)
            cols.append(col)

    if order == 1:
        return X
    return np.hstack(cols) if cols else np.empty((n, 0), dtype=float)

def _load_dataset(path: str | Path | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load dataset and map column aliases to required names.
    Required logical columns: T, P, TC, SV, Idx
    Prints why a CSV is rejected so debugging is easy.
    """

    # Accept common header variations
    aliases = {
        "T":   ["T", "temp", "temperature"],
        "P":   ["P", "press", "pressure"],
        "TC":  ["TC", "tc", "time_code", "timecode"],
        "SV":  ["SV", "setpoint", "sv"],
        "Idx": ["Idx", "idx", "index", "target", "y"],
    }

    def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        lower_map = {c.lower(): c for c in df.columns}
        out = {}
        for k, opts in aliases.items():
            picked = None
            for cand in opts:
                if cand.lower() in lower_map:
                    picked = lower_map[cand.lower()]
                    break
            if picked is None:
                raise KeyError(f"Missing column for '{k}'. Acceptable aliases: {opts}. Found: {list(df.columns)}")
            out[k] = df[picked]
        return pd.DataFrame(out)

    # Helper: attempt to read one CSV with debug prints
    def try_read(csv_path: Path) -> Tuple[np.ndarray, np.ndarray] | None:
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[skip] {csv_path} — could not read CSV: {e}")
            return None
        try:
            df2 = normalize_columns(df)
            print(f"[ok] Using dataset: {csv_path}")
            X = df2[["T", "P", "TC", "SV"]].to_numpy(dtype=float)
            y = df2["Idx"].to_numpy(dtype=float)
            return X, y
        except Exception as e:
            print(f"[skip] {csv_path} — {e}")
            return None

    # If explicit path is provided, use it
    if path is not None:
        res = try_read(Path(path))
        if res is None:
            raise FileNotFoundError(f"Given path {path} does not contain usable columns.")
        return res

    # Otherwise search current directory recursively
    here = Path(".")
    candidates = [*here.glob("*.csv"), *here.glob("**/*.csv")]
    if not candidates:
        raise FileNotFoundError("No CSV files found in this folder (or subfolders).")

    for p in candidates:
        res = try_read(p)
        if res is not None:
            return res

    raise FileNotFoundError("No CSV found with columns that can be mapped to T,P,TC,SV,Idx.")

def run_tests(path: str | Path | None = None) -> None:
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
    # Load and preprocess data
    X, y = _load_dataset(path)
    X_train, X_test, y_train, y_test = preprocess(X, y)

    degrees = [1, 2, 3, 4, 5]

    rows: list[dict] = []

    for deg in degrees:
        # Build polynomial design matrices without bias
        Phi_tr = add_polynomial_features(X_train, order=deg)
        Phi_te = add_polynomial_features(X_test, order=deg)

        # Least squares
        ls = LeastSquares()
        t0 = time.time()
        ls.fit(Phi_tr, y_train)
        time_ls = time.time() - t0

        yhat_tr = ls.predict(Phi_tr)
        yhat_te = ls.predict(Phi_te)

        rows.append({
            "Method": "LeastSquares",
            "Degree": deg,
            "Train_RMSE": _rmse(y_train, yhat_tr),
            "Train_R2": _r2(y_train, yhat_tr),
            "Train_Time_s": time_ls,
            "Test_RMSE": _rmse(y_test, yhat_te),
            "Test_R2": _r2(y_test, yhat_te),
        })

        # Gradient descent
        gd = GradientDescent(
            learning_rate=0.01,
            n_iterations=1500,
            batch_size=64,
            l2=1e-6,
            seed=42
        )
        t0 = time.time()
        gd.fit(Phi_tr, y_train)
        time_gd = time.time() - t0

        yhat_tr = gd.predict(Phi_tr)
        yhat_te = gd.predict(Phi_te)

        rows.append({
            "Method": "GradientDescent",
            "Degree": deg,
            "Train_RMSE": _rmse(y_train, yhat_tr),
            "Train_R2": _r2(y_train, yhat_tr),
            "Train_Time_s": time_gd,
            "Test_RMSE": _rmse(y_test, yhat_te),
            "Test_R2": _r2(y_test, yhat_te),
        })

        # Convert to tensors
        Xtr_t = t.tensor(Phi_tr, dtype=t.float32)
        ytr_t = t.tensor(y_train.reshape(-1, 1), dtype=t.float32)
        Xte_t = t.tensor(Phi_te, dtype=t.float32)

        # DataLoader
        train_loader = t.utils.data.DataLoader(
            t.utils.data.TensorDataset(Xtr_t, ytr_t),
            batch_size=128,
            shuffle=True
        )

        # Model, loss, optimizer from mlp
        device = t.device("cuda" if t.cuda.is_available() else "cpu")
        input_size = Phi_tr.shape[1]
        hidden_layers = [128, 64]
        output_size = 1

        model, criterion, optimizer = setup_model(
            input_size=input_size,
            hidden_layers=hidden_layers,
            output_size=output_size,
            device=device
        )

        t0 = time.time()
        model = train_model(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            num_epochs=100
        )
        time_mlp = time.time() - t0

        # Evaluate
        model.eval()
        with t.no_grad():
            yhat_tr = model(Xtr_t.to(device)).cpu().numpy().ravel()
            yhat_te = model(Xte_t.to(device)).cpu().numpy().ravel()

        rows.append({
            "Method": "MLP",
            "Degree": deg,
            "Train_RMSE": _rmse(y_train, yhat_tr),
            "Train_R2": _r2(y_train, yhat_tr),
            "Train_Time_s": time_mlp,
            "Test_RMSE": _rmse(y_test, yhat_te),
            "Test_R2": _r2(y_test, yhat_te),
        })

    # Results table
    df = pd.DataFrame(
        rows,
        columns=["Method", "Degree", "Train_RMSE", "Train_R2", "Train_Time_s", "Test_RMSE", "Test_R2"]
    )

    # Pretty print to console
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        print(df.to_string(index=False))

    # Save to CSV for the report
    df.to_csv("results_table.csv", index=False)
    print("\nSaved results to results_table.csv")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    run_tests(csv_path) 

