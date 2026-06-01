import pandas as pd
import numpy as np
import matplotlib

# Headless-safe backend (IMPORTANT for RPi5); Stock Signal Detection with Panda
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from datetime import datetime

# ======================================================
# 1. Data source (real-world friendly)
# ======================================================
def load_price_data(
    source="synthetic",
    csv_path=None,
    n=300,
    seed=42
):
    if source == "csv" and csv_path:
        df = pd.read_csv(csv_path, parse_dates=["Date"])
        df.set_index("Date", inplace=True)
        return df[["Close"]]

    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n)
    price = 100 + np.cumsum(np.random.randn(n))
    return pd.DataFrame({"Close": price}, index=dates)


# ======================================================
# 2. Technical indicators
# ======================================================
def add_indicators(
    df,
    ma_fast=5,
    ma_slow=20,
    rsi_period=14,
    momentum_period=10,
    vol_period=20
):
    df = df.copy()

    df["MA_fast"] = df["Close"].rolling(ma_fast).mean()
    df["MA_slow"] = df["Close"].rolling(ma_slow).mean()

    df["Momentum"] = df["Close"] - df["Close"].shift(momentum_period)
    df["Volatility"] = df["Close"].rolling(vol_period).std()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(rsi_period).mean()
    avg_loss = loss.rolling(rsi_period).mean()

    rs = avg_gain / avg_loss
    df["RSI"] = 100 - (100 / (1 + rs))

    return df


# ======================================================
# 3. Dynamic signal logic
# ======================================================
def generate_signals(
    df,
    rsi_buy=70,
    rsi_sell=30,
    vol_threshold=None
):
    df = df.copy()
    df["Signal"] = 0

    bullish = df["MA_fast"] > df["MA_slow"]
    bearish = df["MA_fast"] < df["MA_slow"]

    bullish &= df["RSI"] < rsi_buy
    bearish &= df["RSI"] > rsi_sell

    if vol_threshold is not None:
        bullish &= df["Volatility"] < vol_threshold
        bearish &= df["Volatility"] < vol_threshold

    df.loc[bullish, "Signal"] = 1
    df.loc[bearish, "Signal"] = -1

    df["Crossover"] = df["Signal"].diff()
    df["Position"] = df["Signal"].replace(0, np.nan).ffill().fillna(0)

    return df


# ======================================================
# 4. Save figure (RPi-friendly)
# ======================================================
def save_signals_figure(df, save_dir="results"):
    import os
    os.makedirs(save_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{save_dir}/stock_signal_{timestamp}.png"

    plt.figure(figsize=(11, 5))
    plt.plot(df.index, df["Close"], label="Close", linewidth=1.5)
    plt.plot(df.index, df["MA_fast"], label="MA Fast", alpha=0.8)
    plt.plot(df.index, df["MA_slow"], label="MA Slow", alpha=0.8)

    buy = df[df["Crossover"] == 2]
    sell = df[df["Crossover"] == -2]

    plt.scatter(buy.index, buy["Close"], marker="^", s=80, label="BUY")
    plt.scatter(sell.index, sell["Close"], marker="v", s=80, label="SELL")

    plt.title("Dynamic Stock Signal Detection (RPi5)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(filename, dpi=150)
    plt.close()

    print(f"[OK] Figure saved to: {filename}")


# ======================================================
# 5. Main pipeline
# ======================================================
def main():
    df = load_price_data(source="synthetic")
    df = add_indicators(df)
    df = generate_signals(df)

    print(df.tail(10))
    save_signals_figure(df)


if __name__ == "__main__":
    main()
