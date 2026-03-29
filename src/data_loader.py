"""
data_loader.py
--------------
Pulls SPY price history from Yahoo Finance and computes realized volatility.
Uses yf.Ticker().history() which is more reliable than yf.download() on Windows.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def fetch_prices(ticker: str = "SPY", start: str = "2010-01-01", end: str = "2025-12-31") -> pd.DataFrame:
    """
    Download daily OHLCV data via yf.Ticker().history().
    More reliable than yf.download() on Windows — avoids the timezone bug.
    """
    print(f"Fetching {ticker} prices from {start} to {end}...")

    t = yf.Ticker(ticker)
    df = t.history(start=start, end=end, auto_adjust=True)

    if df.empty:
        raise RuntimeError(
            f"No data returned for {ticker}. "
            "Try: pip install yfinance --upgrade"
        )

    # Normalize column names and drop timezone from index
    df.index = df.index.tz_localize(None)
    df.columns = [c.capitalize() for c in df.columns]
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    print(f"  -> {len(df)} trading days downloaded.")
    return df


def compute_log_returns(df: pd.DataFrame) -> pd.Series:
    """
    Log returns = log(price_today / price_yesterday).
    Standard in quant finance: additive, more normally distributed than % returns.
    """
    return np.log(df["Close"] / df["Close"].shift(1)).dropna()


def compute_realized_vol(log_returns: pd.Series, window: int = 21) -> pd.Series:
    """
    Realized vol = rolling std of log returns, annualized.
    window=21 ~ 1 trading month. Annualized via sqrt(252).
    This is our TARGET variable for both GARCH and LSTM.
    """
    return log_returns.rolling(window).std() * np.sqrt(252)


def build_dataset(ticker: str = "SPY", window: int = 21) -> pd.DataFrame:
    """
    Full pipeline: download -> returns -> vol -> lag features -> save CSV.
    """
    prices       = fetch_prices(ticker)
    log_returns  = compute_log_returns(prices)
    realized_vol = compute_realized_vol(log_returns, window)

    df = pd.DataFrame({
        "close":        prices["Close"],
        "log_return":   log_returns,
        "realized_vol": realized_vol,
    }).dropna()

    # Lag features — will be used as inputs to the LSTM in Stage 3
    df["vol_lag1"]  = df["realized_vol"].shift(1)    # yesterday's vol
    df["vol_lag5"]  = df["realized_vol"].shift(5)    # 1 week ago
    df["vol_lag21"] = df["realized_vol"].shift(21)   # 1 month ago
    df["return_sq"] = df["log_return"] ** 2          # squared return ~ daily variance

    df = df.dropna()

    out_path = DATA_DIR / f"{ticker}_vol_data.csv"
    df.to_csv(out_path)
    print(f"  -> Saved to {out_path}  ({len(df)} rows)")

    return df


if __name__ == "__main__":
    df = build_dataset("SPY")
    print("\nSample:")
    print(df.tail(5).round(4))
    print(f"\nDate range : {df.index[0].date()} -> {df.index[-1].date()}")
    print(f"Avg realized vol : {df['realized_vol'].mean():.2%}")
    print(f"Max realized vol : {df['realized_vol'].max():.2%}  (expect ~80% in Mar 2020)")