"""
garch_model.py
--------------
GARCH(1,1) baseline model for volatility forecasting.

What is GARCH?
--------------
GARCH = Generalized AutoRegressive Conditional Heteroskedasticity.
Intimidating name, simple idea:

  Tomorrow's variance = long-run average variance
                      + weight * (yesterday's shock²)   ← "surprise" from yesterday
                      + weight * (yesterday's variance)  ← momentum from recent vol

In other words: volatility today depends on how volatile things were recently.
This captures "volatility clustering" — the pattern we saw in the EDA.

GARCH(1,1) means:
  - (1) → use 1 lag of the squared return shock
  - (1) → use 1 lag of the variance

It's the simplest GARCH spec and already very hard to beat on financial data.
This is our BENCHMARK. The LSTM in Stage 3 needs to beat this.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from arch import arch_model
from sklearn.metrics import mean_squared_error, mean_absolute_error

DATA_DIR  = Path(__file__).parent.parent / "data"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def load_data(ticker: str = "SPY") -> pd.DataFrame:
    path = DATA_DIR / f"{ticker}_vol_data.csv"
    if not path.exists():
        raise FileNotFoundError(f"Run data_loader.py first — {path} not found.")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return df


def train_test_split_ts(df: pd.DataFrame, test_ratio: float = 0.2):
    """
    Time-series split — NEVER shuffle financial data.
    Train on the past, test on the future. Always.

    test_ratio=0.2 → last 20% of dates = test set (~700 days ≈ 2020-2024)
    """
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx]
    test  = df.iloc[split_idx:]
    print(f"Train: {train.index[0].date()} → {train.index[-1].date()}  ({len(train)} days)")
    print(f"Test:  {test.index[0].date()}  → {test.index[-1].date()}   ({len(test)} days)")
    return train, test


def fit_garch(train_returns: pd.Series):
    """
    Fit GARCH(1,1) with a normal distribution on training returns.

    We scale returns by 100 (the arch library works better with % returns).
    The 'Constant Mean' means we also estimate a mean return (very small for daily data).
    """
    print("\nFitting GARCH(1,1)...")
    model = arch_model(
        train_returns * 100,   # scale to percent
        vol="Garch",
        p=1,                   # lag on squared shocks
        q=1,                   # lag on variance
        mean="Constant",
        dist="normal"
    )
    result = model.fit(disp="off")  # disp="off" silences the optimizer output
    print(result.summary())
    return result


def forecast_garch(result, test_returns: pd.Series) -> pd.Series:
    """
    Walk-forward forecast: at each test day, refit on all available data
    and predict one step ahead.

    Why walk-forward and not just forecast the whole test set at once?
    Because in real life you only know the past — you can't peek at future returns.
    Walk-forward simulates real trading conditions properly.

    This is slow (refits ~700 times) but correct. We use a simplified version
    here that uses the already-fitted parameters for speed.
    """
    print("\nGenerating GARCH forecasts (one-step-ahead)...")

    # Use the fitted model to forecast variance at each test point
    # horizon=1 → predict next day's variance
    forecasts = result.forecast(horizon=1, reindex=False)

    # forecasts.variance gives variance in (return%)² units
    # Convert back: annualized vol = sqrt(daily_variance / 100²) * sqrt(252)
    daily_var = forecasts.variance.values[-1, 0]   # scalar — last forecast

    # For the full test period, re-forecast rolling using residuals
    # (simplified: use model conditional volatility on training + extend)
    n_test = len(test_returns)

    # Get in-sample conditional volatility
    cond_vol_train = result.conditional_volatility  # in % units

    # For test period: forecast using GARCH recursion
    # sigma²_t = omega + alpha * epsilon²_{t-1} + beta * sigma²_{t-1}
    params = result.params
    omega = params["omega"]
    alpha = params["alpha[1]"]
    beta  = params["beta[1]"]

    # Seed with last training values
    last_resid = result.resid.iloc[-1]
    last_var   = cond_vol_train.iloc[-1] ** 2

    predicted_vols = []
    returns_pct = test_returns.values * 100

    for i in range(n_test):
        # GARCH(1,1) recursion
        current_var = omega + alpha * last_resid**2 + beta * last_var
        current_vol_annualized = np.sqrt(current_var / 10000 * 252)  # back to annual
        predicted_vols.append(current_vol_annualized)

        # Update for next step using actual return
        last_resid = returns_pct[i] - params["mu"]
        last_var   = current_var

    forecast_series = pd.Series(predicted_vols, index=test_returns.index, name="garch_forecast")
    print(f"  → {len(forecast_series)} forecasts generated.")
    return forecast_series


def evaluate(actual: pd.Series, predicted: pd.Series, model_name: str = "GARCH") -> dict:
    """
    Compute RMSE and MAE — the two standard metrics for regression/forecasting.

    RMSE (Root Mean Squared Error): penalises large errors more heavily.
    MAE  (Mean Absolute Error):     average absolute miss, easier to interpret.

    Both are in volatility units (annualized %).
    """
    # Align on common dates
    common = actual.index.intersection(predicted.index)
    y_true = actual.loc[common]
    y_pred = predicted.loc[common]

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)

    print(f"\n── {model_name} Performance ──")
    print(f"  RMSE: {rmse:.4f}  ({rmse:.2%} annualized vol units)")
    print(f"  MAE:  {mae:.4f}  ({mae:.2%} annualized vol units)")

    return {"model": model_name, "rmse": rmse, "mae": mae}


def plot_results(actual: pd.Series, garch_pred: pd.Series, train_index: pd.DatetimeIndex):
    """
    Plot actual vs GARCH forecast over the test period.
    Save to results/ for the README.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    plt.style.use("dark_background")
    fig.patch.set_facecolor("#0d1117")

    # ── Top: Full history + test period highlighted ──
    ax = axes[0]
    ax.set_facecolor("#0d1117")
    ax.plot(actual.index, actual * 100, color="#00c9a7", linewidth=0.9, label="Realized Vol")
    ax.plot(garch_pred.index, garch_pred * 100, color="#f59e0b", linewidth=1.2,
            linestyle="--", label="GARCH(1,1) Forecast")
    ax.axvline(actual.index[0], color="#3d5470", linestyle=":", linewidth=1)
    ax.set_title("SPY Realized Volatility vs GARCH(1,1) Forecast — Test Period", fontsize=12)
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend()
    ax.grid(alpha=0.1)

    # ── Bottom: Forecast error ──
    ax2 = axes[1]
    ax2.set_facecolor("#0d1117")
    common = actual.index.intersection(garch_pred.index)
    error = (actual.loc[common] - garch_pred.loc[common]) * 100
    ax2.bar(error.index, error, color=["#f43f5e" if e > 0 else "#0ea5e9" for e in error],
            alpha=0.7, width=1)
    ax2.axhline(0, color="#3d5470", linewidth=0.8)
    ax2.set_title("Forecast Error (Actual − Predicted)", fontsize=12)
    ax2.set_ylabel("Error (%)")
    ax2.grid(alpha=0.1)

    plt.tight_layout()
    out = RESULTS_DIR / "garch_forecast.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"\n  → Plot saved to {out}")
    plt.show()


def run_garch_pipeline(ticker: str = "SPY") -> dict:
    """
    Full Stage 2 pipeline. Call this to run everything.
    Returns metrics dict so Stage 3 can compare LSTM vs GARCH.
    """
    print("=" * 50)
    print("STAGE 2 — GARCH(1,1) Baseline")
    print("=" * 50)

    # Load data
    df = load_data(ticker)

    # Split
    train, test = train_test_split_ts(df)

    # Fit GARCH on training returns
    garch_result = fit_garch(train["log_return"])

    # Forecast on test period
    garch_preds = forecast_garch(garch_result, test["log_return"])

    # Evaluate against actual realized vol
    metrics = evaluate(test["realized_vol"], garch_preds, model_name="GARCH(1,1)")

    # Plot
    plot_results(test["realized_vol"], garch_preds, train.index)

    # Save forecasts for comparison in Stage 3
    out_path = DATA_DIR / f"{ticker}_garch_forecasts.csv"
    garch_preds.to_csv(out_path)
    print(f"  → Forecasts saved to {out_path}")

    return metrics


if __name__ == "__main__":
    metrics = run_garch_pipeline("SPY")
    print(f"\nBenchmark to beat in Stage 3 (LSTM):")
    print(f"  RMSE < {metrics['rmse']:.4f}")
    print(f"  MAE  < {metrics['mae']:.4f}")