"""
lstm_model.py
-------------
LSTM model for volatility forecasting.

Architecture:
    Input  → LSTM (64 units) → Dropout → LSTM (32 units) → Dropout → Linear → Output

Why two LSTM layers?
    The first layer learns low-level temporal patterns (short-term vol momentum).
    The second layer learns higher-level patterns on top of those (regime behaviour).
    More than 2 layers rarely helps on financial time-series and risks overfitting.

Why Dropout?
    Randomly zeros out neurons during training, forcing the network to not rely
    on any single neuron. Regularisation — reduces overfitting on financial data
    which is inherently noisy.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import mean_squared_error, mean_absolute_error

from features import prepare_lstm_data

RESULTS_DIR = Path(__file__).parent.parent / "results"
DATA_DIR    = Path(__file__).parent.parent / "data"
RESULTS_DIR.mkdir(exist_ok=True)


# ── Model Definition ────────────────────────────────────────────────────────

class VolLSTM(nn.Module):
    """
    Two-layer LSTM with dropout for volatility forecasting.

    Args:
        input_size  : number of features per timestep (5 in our case)
        hidden_size : number of LSTM units per layer (64)
        num_layers  : number of stacked LSTM layers (2)
        dropout     : dropout rate between layers (0.2)
    """
    def __init__(self, input_size=5, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True    # input shape: (batch, seq_len, features)
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)   # single output: tomorrow's vol

    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        lstm_out, _ = self.lstm(x)
        # Take only the last timestep's output
        last_out = lstm_out[:, -1, :]         # shape: (batch_size, hidden_size)
        out = self.dropout(last_out)
        out = self.fc(out)                    # shape: (batch_size, 1)
        return out.squeeze(-1)                # shape: (batch_size,)


# ── Training ────────────────────────────────────────────────────────────────

def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    input_size: int = 5,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.2,
    lr: float = 1e-3,
    epochs: int = 50,
    batch_size: int = 32,
):
    """
    Train the LSTM using mini-batch gradient descent with Adam optimiser.

    Adam = Adaptive Moment Estimation. Better than plain SGD for time-series:
    it adjusts the learning rate per-parameter based on gradient history.

    Loss function: MSE (Mean Squared Error) between predicted and actual vol.
    We use MSE during training because it penalises large errors more,
    which is important — we really don't want to miss a vol spike.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = VolLSTM(input_size, hidden_size, num_layers, dropout).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    # Convert to tensors
    X_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_t = torch.tensor(y_train, dtype=torch.float32).to(device)

    # Simple manual train/val split (last 10% of training data as validation)
    val_split = int(len(X_t) * 0.9)
    X_val, y_val = X_t[val_split:], y_t[val_split:]
    X_t,   y_t   = X_t[:val_split], y_t[:val_split]

    history = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        # Shuffle batches each epoch
        perm = torch.randperm(len(X_t))
        X_t, y_t = X_t[perm], y_t[perm]

        train_losses = []
        for i in range(0, len(X_t), batch_size):
            xb = X_t[i : i + batch_size]
            yb = y_t[i : i + batch_size]

            optimiser.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            # Gradient clipping — prevents exploding gradients in RNNs
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            train_losses.append(loss.item())

        # Validation loss
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = criterion(val_pred, y_val).item()

        train_loss = np.mean(train_losses)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        # Save best model weights
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}  "
                  f"train_loss: {train_loss:.6f}  val_loss: {val_loss:.6f}")

    # Restore best weights
    model.load_state_dict(best_state)
    print(f"\nBest val_loss: {best_val_loss:.6f}")
    return model, history, device


# ── Evaluation ──────────────────────────────────────────────────────────────

def evaluate_lstm(model, X_test, y_test, device):
    """Generate predictions and compute RMSE/MAE."""
    model.eval()
    X_t = torch.tensor(X_test, dtype=torch.float32).to(device)

    with torch.no_grad():
        preds = model(X_t).cpu().numpy()

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae  = mean_absolute_error(y_test, preds)

    print(f"\n── LSTM Performance ──")
    print(f"  RMSE: {rmse:.4f}  ({rmse:.2%} annualized vol units)")
    print(f"  MAE:  {mae:.4f}  ({mae:.2%} annualized vol units)")
    print(f"\n── vs GARCH Baseline ──")
    print(f"  GARCH RMSE: 0.0333  |  LSTM RMSE: {rmse:.4f}  "
          f"({'BETTER' if rmse < 0.0333 else 'WORSE'} by {abs(rmse - 0.0333):.4f})")
    print(f"  GARCH MAE:  0.0245  |  LSTM MAE:  {mae:.4f}  "
          f"({'BETTER' if mae < 0.0245 else 'WORSE'} by {abs(mae - 0.0245):.4f})")

    return preds, {"model": "LSTM", "rmse": rmse, "mae": mae}


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_training_history(history: dict):
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    ax.plot(history["train_loss"], color="#00c9a7", linewidth=1.2, label="Train Loss")
    ax.plot(history["val_loss"],   color="#f59e0b", linewidth=1.2, label="Val Loss", linestyle="--")
    ax.set_title("LSTM Training History — MSE Loss", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()
    ax.grid(alpha=0.1)
    plt.tight_layout()
    out = RESULTS_DIR / "lstm_training_loss.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"Saved → {out}")
    plt.show()


def plot_forecast(y_test, preds, test_dates, garch_preds_path=None):
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.patch.set_facecolor("#0d1117")

    # Load GARCH forecasts for comparison if available
    garch_preds = None
    if garch_preds_path and garch_preds_path.exists():
        garch_df = pd.read_csv(garch_preds_path, index_col=0, parse_dates=True)
        common   = garch_df.index.intersection(test_dates)
        garch_preds = garch_df.loc[common, "garch_forecast"].values[:len(y_test)]

    # ── Top: Actual vs LSTM (vs GARCH) ──
    ax = axes[0]
    ax.set_facecolor("#0d1117")
    ax.plot(test_dates, y_test * 100,   color="#00c9a7", linewidth=1.0, label="Realized Vol")
    ax.plot(test_dates, preds * 100,    color="#0ea5e9", linewidth=1.2,
            linestyle="--", label="LSTM Forecast")
    if garch_preds is not None:
        ax.plot(test_dates[:len(garch_preds)], garch_preds * 100,
                color="#f59e0b", linewidth=0.8, linestyle=":", alpha=0.7, label="GARCH(1,1)")
    ax.set_title("SPY Realized Vol vs LSTM Forecast — Test Period (2022–2024)", fontsize=12)
    ax.set_ylabel("Annualized Volatility (%)")
    ax.legend()
    ax.grid(alpha=0.1)

    # ── Bottom: Error comparison ──
    ax2 = axes[1]
    ax2.set_facecolor("#0d1117")
    error_lstm = (y_test - preds) * 100
    ax2.bar(test_dates, error_lstm,
            color=["#f43f5e" if e > 0 else "#0ea5e9" for e in error_lstm],
            alpha=0.7, width=1, label="LSTM Error")
    ax2.axhline(0, color="#3d5470", linewidth=0.8)
    ax2.set_title("LSTM Forecast Error (Actual − Predicted)", fontsize=12)
    ax2.set_ylabel("Error (%)")
    ax2.grid(alpha=0.1)

    plt.tight_layout()
    out = RESULTS_DIR / "lstm_forecast.png"
    plt.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    print(f"Saved → {out}")
    plt.show()


# ── Full Pipeline ────────────────────────────────────────────────────────────

def run_lstm_pipeline(ticker: str = "SPY", window: int = 60, epochs: int = 50):
    print("=" * 50)
    print("STAGE 3 — LSTM Volatility Model")
    print("=" * 50)

    # Prepare data
    X_train, y_train, X_test, y_test, scaler, test_dates, df = \
        prepare_lstm_data(ticker, window)

    # Train
    model, history, device = train_model(X_train, y_train, epochs=epochs)

    # Evaluate
    preds, metrics = evaluate_lstm(model, X_test, y_test, device)

    # Save predictions
    pred_df = pd.DataFrame({"lstm_forecast": preds}, index=test_dates)
    pred_path = DATA_DIR / f"{ticker}_lstm_forecasts.csv"
    pred_df.to_csv(pred_path)
    print(f"Predictions saved → {pred_path}")

    # Save model weights
    model_path = DATA_DIR / "lstm_weights.pt"
    torch.save(model.state_dict(), model_path)
    print(f"Model weights saved → {model_path}")

    # Plots
    plot_training_history(history)
    plot_forecast(y_test, preds, test_dates,
                  garch_preds_path=DATA_DIR / f"{ticker}_garch_forecasts.csv")

    return metrics


if __name__ == "__main__":
    metrics = run_lstm_pipeline("SPY", window=60, epochs=50)