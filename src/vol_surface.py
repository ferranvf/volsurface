"""
vol_surface.py
--------------
Pulls live SPY options chain from Yahoo Finance and plots the
implied volatility surface — IV across strike prices and expiration dates.

Implied Volatility (IV) = the market's forward-looking expectation of volatility,
backed out from option prices using the Black-Scholes formula.

Unlike realized vol (what happened), IV is what the market THINKS will happen.
The surface shows how IV varies by:
  - Strike price  (x-axis): OTM puts carry higher IV = the "volatility skew"
  - Expiration    (y-axis): short-dated options are pricier during stress = "term structure"
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.interpolate import RBFInterpolator
from scipy.stats import norm
from pathlib import Path
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR    = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)


# ── Black-Scholes IV solver ──────────────────────────────────────────────────

def bs_call_price(S, K, T, r, sigma):
    """Black-Scholes call price."""
    if T <= 0 or sigma <= 0:
        return max(S - K, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put_price(S, K, T, r, sigma):
    """Black-Scholes put price."""
    if T <= 0 or sigma <= 0:
        return max(K - S, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def implied_vol(market_price, S, K, T, r, option_type="call",
                tol=1e-6, max_iter=200):
    """
    Newton-Raphson solver for implied volatility.

    We know the market price of the option. We know S, K, T, r.
    We want to find the sigma that makes Black-Scholes match the market price.
    This is solved numerically — there's no closed-form inverse.

    Newton-Raphson: sigma_new = sigma_old - f(sigma) / f'(sigma)
    where f(sigma) = BS_price(sigma) - market_price
    and   f'(sigma) = vega (sensitivity of price to vol)
    """
    sigma = 0.3  # initial guess: 30% vol
    price_fn = bs_call_price if option_type == "call" else bs_put_price

    for _ in range(max_iter):
        price = price_fn(S, K, T, r, sigma)
        diff  = price - market_price

        if abs(diff) < tol:
            return sigma

        # Vega = dPrice/dSigma (same formula for calls and puts)
        if T > 0:
            d1   = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
            vega = S * norm.pdf(d1) * np.sqrt(T)
        else:
            return np.nan

        if vega < 1e-10:
            return np.nan

        sigma -= diff / vega
        if sigma <= 0:
            sigma = 1e-4

    return np.nan   # did not converge


# ── Options data fetcher ─────────────────────────────────────────────────────

def fetch_options_chain(ticker: str = "SPY", r: float = 0.05) -> pd.DataFrame:
    """
    Pull live options chain from Yahoo Finance.
    Compute IV for each contract and return a clean DataFrame.

    r = risk-free rate (approximate with current 3-month T-bill rate)
    """
    print(f"Fetching {ticker} options chain...")
    t   = yf.Ticker(ticker)
    S   = t.history(period="1d")["Close"].iloc[-1]   # current price
    print(f"  Current {ticker} price: ${S:.2f}")

    expirations = t.options
    print(f"  Available expirations: {len(expirations)}")

    records = []
    today   = pd.Timestamp.now().normalize()

    for exp in expirations[:12]:   # use first 12 expirations (~1 year out)
        exp_date = pd.Timestamp(exp)
        T        = (exp_date - today).days / 365.0

        if T <= 0.01:   # skip expired or same-day
            continue

        try:
            chain = t.option_chain(exp)
        except Exception:
            continue

        # Use puts for OTM puts (K < S) and calls for OTM calls (K > S)
        # OTM options have cleaner IV signals — ITM options have bid-ask spread issues
        puts  = chain.puts[chain.puts["strike"] < S * 1.05].copy()
        calls = chain.calls[chain.calls["strike"] > S * 0.95].copy()

        for _, row in puts.iterrows():
            K           = row["strike"]
            mid_price   = (row["bid"] + row["ask"]) / 2
            moneyness   = K / S

            # Filter: reasonable strikes and liquid contracts
            if mid_price < 0.05 or moneyness < 0.7 or moneyness > 1.3:
                continue
            if row["bid"] <= 0 or row["ask"] <= 0:
                continue

            iv = implied_vol(mid_price, S, K, T, r, option_type="put")
            if iv and 0.01 < iv < 3.0:
                records.append({
                    "expiration": exp,
                    "strike":     K,
                    "moneyness":  moneyness,
                    "T":          T,
                    "DTE":        round(T * 365),
                    "IV":         iv,
                    "type":       "put",
                    "mid_price":  mid_price,
                    "volume":     row.get("volume", 0),
                })

        for _, row in calls.iterrows():
            K           = row["strike"]
            mid_price   = (row["bid"] + row["ask"]) / 2
            moneyness   = K / S

            if mid_price < 0.05 or moneyness < 0.7 or moneyness > 1.3:
                continue
            if row["bid"] <= 0 or row["ask"] <= 0:
                continue

            iv = implied_vol(mid_price, S, K, T, r, option_type="call")
            if iv and 0.01 < iv < 3.0:
                records.append({
                    "expiration": exp,
                    "strike":     K,
                    "moneyness":  moneyness,
                    "T":          T,
                    "DTE":        round(T * 365),
                    "IV":         iv,
                    "type":       "call",
                    "mid_price":  mid_price,
                    "volume":     row.get("volume", 0),
                })

    df = pd.DataFrame(records)
    print(f"  -> {len(df)} valid option contracts with IV computed.")

    # Save raw data
    df.to_csv(DATA_DIR / f"{ticker}_options_chain.csv", index=False)
    return df, S


# ── Surface interpolation & plotting ────────────────────────────────────────

def build_vol_surface(df: pd.DataFrame, S: float, ticker: str = "SPY"):
    """
    Interpolate scattered (moneyness, DTE, IV) points onto a smooth grid
    using Radial Basis Function interpolation, then plot as a 3D surface.

    Why interpolate? Options trade at discrete strikes and expirations.
    The surface needs to be continuous to be useful for pricing.
    RBF interpolation fits a smooth function through all observed points.
    """
    print("\nBuilding volatility surface...")

    # Clean: remove outliers (IV > 150% is almost certainly a data error)
    df = df[df["IV"] < 1.5].copy()

    # Use moneyness (K/S) on x-axis instead of raw strike
    # Moneyness = 1.0 means at-the-money. < 1 = puts, > 1 = calls.
    x = df["moneyness"].values
    y = df["DTE"].values
    z = df["IV"].values * 100    # convert to percentage

    # Fit RBF interpolator
    points = np.column_stack([x, y])
    rbf    = RBFInterpolator(points, z, smoothing=2.0, kernel="thin_plate_spline")

    # Build grid for the surface
    x_grid = np.linspace(x.min(), x.max(), 60)
    y_grid = np.linspace(y.min(), y.max(), 60)
    xx, yy = np.meshgrid(x_grid, y_grid)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    zz = rbf(grid_points).reshape(xx.shape)
    zz = np.clip(zz, 0, 150)    # clip any interpolation artefacts

    # ── Plotly 3D surface ──
    fig = go.Figure()

    # Surface
    fig.add_trace(go.Surface(
        x=x_grid,
        y=y_grid,
        z=zz,
        colorscale="Viridis",
        opacity=0.88,
        colorbar=dict(title="IV (%)", thickness=15),
        hovertemplate=(
            "Moneyness: %{x:.3f}<br>"
            "DTE: %{y:.0f} days<br>"
            "IV: %{z:.1f}%<extra></extra>"
        ),
    ))

    # Scatter: actual observed data points overlaid on surface
    fig.add_trace(go.Scatter3d(
        x=df["moneyness"].values,
        y=df["DTE"].values,
        z=df["IV"].values * 100,
        mode="markers",
        marker=dict(size=2.5, color="#00c9a7", opacity=0.6),
        name="Observed options",
        hovertemplate=(
            "Moneyness: %{x:.3f}<br>"
            "DTE: %{y:.0f}d<br>"
            "IV: %{z:.1f}%<extra></extra>"
        ),
    ))

    fig.update_layout(
        title=dict(
            text=f"{ticker} Implied Volatility Surface  |  S = ${S:.2f}",
            font=dict(size=16, color="white"),
            x=0.5,
        ),
        scene=dict(
            xaxis=dict(title="Moneyness (K/S)", backgroundcolor="#0d1117",
                       gridcolor="#1e2d42", color="white"),
            yaxis=dict(title="Days to Expiration", backgroundcolor="#0d1117",
                       gridcolor="#1e2d42", color="white"),
            zaxis=dict(title="Implied Vol (%)", backgroundcolor="#0d1117",
                       gridcolor="#1e2d42", color="white"),
            bgcolor="#0d1117",
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.8)),
        ),
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=60, b=0),
        height=650,
    )

    # Save as interactive HTML (can be embedded in GitHub README or portfolio site)
    html_out = RESULTS_DIR / f"{ticker}_vol_surface.html"
    fig.write_html(str(html_out))
    print(f"  -> Interactive surface saved: {html_out}")

    # Also save static PNG for README
    try:
        png_out = RESULTS_DIR / f"{ticker}_vol_surface.png"
        fig.write_image(str(png_out), width=1200, height=650, scale=1.5)
        print(f"  -> Static image saved: {png_out}")
    except Exception:
        print("  -> PNG export skipped (install kaleido: pip install kaleido)")

    fig.show()
    return fig


def run_surface_pipeline(ticker: str = "SPY"):
    print("=" * 50)
    print("STAGE 4 — Implied Volatility Surface")
    print("=" * 50)

    df, S = fetch_options_chain(ticker)

    if len(df) < 20:
        raise RuntimeError("Not enough options data. Check market hours or try again.")

    fig = build_vol_surface(df, S, ticker)
    print("\nStage 4 complete.")
    return fig


if __name__ == "__main__":
    run_surface_pipeline("SPY")