# VolSurface — Deep Learning Volatility Forecaster

> Hybrid GARCH-LSTM model for realized volatility forecasting on SPY, with implied volatility surface visualization.

---

## Overview

This project forecasts equity volatility using a combination of classical econometrics (GARCH) and deep learning (LSTM), then visualizes the results as a 3D implied volatility surface — the kind of tool used daily by options traders and risk managers.

**Why volatility forecasting?**
Volatility is the core input to options pricing (Black-Scholes), risk management (VaR), and portfolio construction. Better vol forecasts = better pricing, better hedging, better risk control.

---

## Results

| Model | RMSE | MAE |
|-------|------|-----|
| GARCH(1,1) baseline | 3.33% | 2.45% |
| **LSTM (2-layer, 60d window)** | **1.32%** | **0.69%** |

**60% RMSE improvement** over GARCH on out-of-sample test period (2023–2026), including the April 2025 tariff volatility spike unseen during training.

---

## Architecture

```
Raw Prices — yfinance (SPY, 2010–2025, 3,731 trading days)
       |
       v
Log Returns + 21-Day Realized Volatility        src/data_loader.py
       |
       |————————————————|
       |                |
  GARCH(1,1)          LSTM                       src/garch_model.py
  (baseline)       2-layer, 60d window           src/lstm_model.py
       |                |
       |————————————————|
       |
  Benchmark + Backtest (2023–2026)
       |
       v
  Implied Volatility Surface                     src/vol_surface.py
  (live SPY options chain, RBF interpolation)
```

---

## Pipeline — 4 Stages

### Stage 1 — Data & EDA
- Downloads 15 years of SPY daily OHLCV data via `yfinance`
- Computes 21-day realized volatility (annualized) as the forecast target
- Engineers lag features: `vol_lag1`, `vol_lag5`, `vol_lag21`, `return_sq`
- EDA: volatility time series, return distribution, vol clustering analysis

**Key findings:**
- Average realized vol: **14.6%** (long-run SPY baseline)
- Max realized vol: **93.7%** on 2020-04-06 (COVID crash)
- Return kurtosis: **11.63** vs 3.0 for normal distribution — pronounced fat tails
- Volatility clusters: high-vol regimes persist for weeks to months

### Stage 2 — GARCH(1,1) Baseline
- Fits GARCH(1,1) on training returns (2010–2022) using maximum likelihood
- Walk-forward one-step-ahead forecast on test set (2023–2026)
- Estimated parameters: `alpha=0.19`, `beta=0.77`, `alpha+beta=0.96` (highly persistent)

**Benchmark:**
- RMSE: **3.33%** | MAE: **2.45%**

### Stage 3 — LSTM Volatility Model
- 2-layer LSTM with dropout, trained on 60-day sliding window sequences
- Input features: `[realized_vol, vol_lag1, vol_lag5, vol_lag21, return_sq]`
- Adam optimiser, MSE loss, gradient clipping, best-weights checkpointing
- ~67,000 trainable parameters — deliberately small to avoid overfitting on noisy financial data

**Results:**
- RMSE: **1.32%** | MAE: **0.69%**
- **60% improvement on RMSE** vs GARCH baseline
- **72% improvement on MAE** vs GARCH baseline
- Accurately tracks the April 2025 tariff vol spike (~52%) despite being trained on pre-2022 data

### Stage 4 — Implied Volatility Surface
- Fetches live SPY options chain via `yfinance` (12 expirations, ~1 year out)
- Computes implied volatility for each contract via Newton-Raphson Black-Scholes inversion
- Interpolates scattered (moneyness, DTE, IV) points onto a smooth grid using RBF interpolation
- Renders interactive 3D Plotly surface

**Key observations:**
- Clear volatility skew: OTM puts carry 50%+ IV vs ~27% for equidistant OTM calls
- Inverted term structure: short-dated IV > long-dated IV — near-term stress signal
- ATM IV > realized vol → positive vol risk premium (market charges for uncertainty)

---

## Visualizations

### SPY 21-Day Realized Volatility (2010–2025)
![Realized Vol](results/realized_vol_timeseries.png)

### LSTM vs GARCH Forecast — Test Period
![LSTM Forecast](results/lstm_forecast.png)

### GARCH(1,1) Baseline Forecast
![GARCH Forecast](results/garch_forecast.png)

### Volatility Smile — Nearest Expiry
![Vol Smile](results/vol_smile.png)

### Training Loss Curve
![Training Loss](results/lstm_training_loss.png)

---

## Project Structure

```
volsurface/
├── data/                        # CSV files (gitignored)
│   ├── SPY_vol_data.csv
│   ├── SPY_garch_forecasts.csv
│   └── SPY_lstm_forecasts.csv
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   ├── 02_garch.ipynb           # GARCH baseline
│   ├── 03_lstm.ipynb            # LSTM model training & evaluation
│   └── 04_surface.ipynb         # Implied volatility surface
├── results/                     # Saved charts and interactive HTML
│   ├── realized_vol_timeseries.png
│   ├── garch_forecast.png
│   ├── lstm_forecast.png
│   ├── lstm_training_loss.png
│   ├── vol_smile.png
│   └── SPY_vol_surface.html     # Interactive 3D surface
├── src/
│   ├── data_loader.py           # Price download + realized vol pipeline
│   ├── features.py              # Sliding window dataset builder
│   ├── garch_model.py           # GARCH(1,1) fit, forecast, evaluation
│   ├── lstm_model.py            # LSTM architecture, training, evaluation
│   └── vol_surface.py           # Options chain fetch + IV surface
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/volsurface.git
cd volsurface

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install torch               # Install PyTorch separately
```

Run the notebooks in order:

```bash
# Open JupyterLab
jupyter lab

# Then run:
# notebooks/01_eda.ipynb
# notebooks/02_garch.ipynb
# notebooks/03_lstm.ipynb
# notebooks/04_surface.ipynb
```

Or run the full pipeline directly from scripts:

```bash
python src/data_loader.py    # Stage 1 — fetch data
python src/garch_model.py    # Stage 2 — GARCH baseline
python src/lstm_model.py     # Stage 3 — LSTM model
python src/vol_surface.py    # Stage 4 — IV surface
```

---

## Stack

`Python` · `PyTorch` · `arch (GARCH)` · `yfinance` · `scipy` · `scikit-learn` · `Plotly` · `Pandas` · `NumPy` · `Matplotlib`

---

## Key Concepts

| Concept | Where used |
|---------|-----------|
| Realized volatility | Target variable — rolling 21d std of log returns, annualized |
| Log returns | More normally distributed than % returns, additive over time |
| GARCH(1,1) | Classical vol model — persistence parameter alpha+beta=0.96 |
| Sliding window | LSTM input — 60 days of history to predict next day's vol |
| MinMaxScaler | Feature scaling — fit on train only to prevent data leakage |
| Walk-forward split | Time-based train/test — never shuffle financial time-series |
| Implied volatility | Market's forward vol expectation, backed out from option prices via BS inversion |
| Volatility skew | OTM puts carry higher IV than equidistant OTM calls — structural feature since 1987 |
| Term structure | IV varying by expiration — inverted during stress, upward sloping in calm markets |

---

## Author

**Ferran Vera Filella** — Data Engineer | AI & Machine Learning  
[LinkedIn](https://www.linkedin.com/in/ferran-vera-filella) · ferran.vera.filella@gmail.com