"""
features.py
-----------
Builds the sliding window dataset for the LSTM.

The LSTM doesn't take a single row as input — it takes a SEQUENCE of rows.
We use a 60-day lookback window: for each day t, the input is days [t-60 ... t-1]
and the target is realized_vol on day t.

This is called a supervised time-series problem with a sliding window.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

DATA_DIR = Path(__file__).parent.parent / "data"


def load_data(ticker: str = "SPY") -> pd.DataFrame:
    path = DATA_DIR / f"{ticker}_vol_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run data_loader.py first — {path} not found.")
    return pd.read_csv(path, index_col=0, parse_dates=True)


def get_feature_cols() -> list:
    """
    The 5 input features fed to the LSTM at each timestep.
    All already computed in data_loader.py.
    """
    return ["realized_vol", "vol_lag1", "vol_lag5", "vol_lag21", "return_sq"]


def train_test_split_ts(df: pd.DataFrame, test_ratio: float = 0.2):
    """Same split as GARCH — must be identical for fair comparison."""
    split_idx = int(len(df) * (1 - test_ratio))
    return df.iloc[:split_idx], df.iloc[split_idx:]


def build_sequences(data: np.ndarray, target: np.ndarray, window: int = 60):
    """
    Convert a flat array into (X, y) pairs for the LSTM.

    For each position i, X[i] = data[i : i+window]  (shape: window x n_features)
                         y[i] = target[i + window]   (scalar: next day's vol)

    Example with window=3, data=[1,2,3,4,5]:
        X[0] = [1,2,3],  y[0] = 4
        X[1] = [2,3,4],  y[1] = 5
    """
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i : i + window])
        y.append(target[i + window])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def prepare_lstm_data(ticker: str = "SPY", window: int = 60):
    """
    Full feature pipeline:
    1. Load data
    2. Split train/test (time-based, no shuffling)
    3. Scale features to [0, 1] — fit scaler on train only to avoid leakage
    4. Build sliding window sequences
    5. Return everything needed for training and evaluation

    Returns:
        X_train, y_train  — training sequences and targets
        X_test,  y_test   — test sequences and targets
        scaler            — fitted scaler (needed to inverse-transform predictions)
        test_dates        — dates corresponding to each test prediction
        df                — original dataframe (for plotting)
    """
    df = load_data(ticker)
    feature_cols = get_feature_cols()

    train_df, test_df = train_test_split_ts(df)

    # Scale features to [0,1]
    # IMPORTANT: fit scaler on TRAIN only, then apply to both train and test.
    # If you fit on all data, you leak future information into the model. Never do that.
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_df[feature_cols])
    test_scaled  = scaler.transform(test_df[feature_cols])

    # Target is realized_vol (index 0 in feature_cols)
    train_target = train_df["realized_vol"].values
    test_target  = test_df["realized_vol"].values

    # Build sequences
    X_train, y_train = build_sequences(train_scaled, train_target, window)
    X_test,  y_test  = build_sequences(test_scaled,  test_target,  window)

    # Dates for each test prediction (offset by window to align with y_test)
    test_dates = test_df.index[window:]

    print(f"X_train shape : {X_train.shape}   (sequences x timesteps x features)")
    print(f"X_test  shape : {X_test.shape}")
    print(f"y_train shape : {y_train.shape}")
    print(f"y_test  shape : {y_test.shape}")

    return X_train, y_train, X_test, y_test, scaler, test_dates, df