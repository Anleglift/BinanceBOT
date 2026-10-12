from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR)) if str(ROOT_DIR) not in sys.path else None

from dotenv import load_dotenv
from datetime import datetime
import pandas as pd
import numpy as np
import psycopg2
import requests
import json
import os

load_dotenv()


def fetch_binance_klines(symbol="BTCUSDT", interval="1d", limit=100):
    # Interval represents the interval of the candlestick data (e.g., "1d" for daily, "1h" for hourly)
    # Limit represents the number of candlesticks to fetch (e.g., 100 for the last 100 days)
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
    response = requests.get(url)
    data = response.json()

    # Binance klines format: [Open time, Open, High, Low, Close, Volume, Close time, ...]
    df = pd.DataFrame(
        data,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )

    # Convert types to float
    df["close"] = df["close"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["open"] = df["open"].astype(float)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")

    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def calculate_ema(df, period=50):
    # We are using panda's built-in ewm (exponential weighted function) to calculate EMA
    df["EMA_50"] = df["close"].ewm(span=period, adjust=False).mean()
    return df


def calculate_adx(df, period=14):
    df = df.copy()

    # 1. Calculate Directional Movement (+DM and -DM)

    # Calculates the upward price by subtracting the previous high from the current high,
    # and the downward price by subtracting the current low from the previous low.
    df["up_move"] = df["high"] - df["high"].shift(1)
    df["down_move"] = df["low"].shift(1) - df["low"]

    # If the upward price is greater than the downward price and greater than zero, we set +DM to the upward price; otherwise, it's zero.
    df["plus_dm"] = np.where(
        (df["up_move"] > df["down_move"]) & (df["up_move"] > 0), df["up_move"], 0.0
    )
    # If the downward price is greater than the upward price and greater than zero, we set -DM to the downward price; otherwise, it's zero.
    df["minus_dm"] = np.where(
        (df["down_move"] > df["up_move"]) & (df["down_move"] > 0), df["down_move"], 0.0
    )

    # 2. Calculate True Range (TR)
    df["hl"] = df["high"] - df["low"]
    df["hc"] = np.abs(df["high"] - df["close"].shift(1))
    df["lc"] = np.abs(df["low"] - df["close"].shift(1))
    df["tr"] = df[["hl", "hc", "lc"]].max(axis=1)

    # 3. Smooth TR, +DM, -DM using Wilders smoothing (approximated via EMA with alpha = 1/period)
    alpha = 1.0 / period
    df["tr_smooth"] = df["tr"].ewm(alpha=alpha, adjust=False).mean()
    df["plus_dm_smooth"] = df["plus_dm"].ewm(alpha=alpha, adjust=False).mean()
    df["minus_dm_smooth"] = df["minus_dm"].ewm(alpha=alpha, adjust=False).mean()

    # 4. Calculate +DI and -DI
    df["plus_di"] = (df["plus_dm_smooth"] / df["tr_smooth"]) * 100.0
    df["minus_di"] = (df["minus_dm_smooth"] / df["tr_smooth"]) * 100.0

    # 5. Calculate DX and ADX
    df["dx"] = (
        np.abs(df["plus_di"] - df["minus_di"]) / (df["plus_di"] + df["minus_di"])
    ) * 100.0
    df["adx"] = df["dx"].ewm(alpha=alpha, adjust=False).mean()

    return df


def evaluate_coin_market_regime(symbol):
    # Fetch recent daily candles for the specified coin
    df = fetch_binance_klines(symbol=symbol, interval="1d", limit=100)
    df = calculate_ema(df, period=50)
    df = calculate_adx(df, period=14)

    latest = df.iloc[-1]
    current_price = latest["close"]
    ema_50 = latest["EMA_50"]
    current_adx = latest["adx"]

    # Define Regime Conditions
    is_above_ema = current_price > ema_50
    is_trending = current_adx >= 22
    is_stagnant = current_adx < 18

    print(
        f"Current {symbol} Price: {current_price} | 50 EMA: {ema_50} | ADX: {current_adx:.2f}"
    )

    if is_above_ema and is_trending:
        return 1, is_above_ema, current_adx
    elif is_stagnant or not is_above_ema:
        return 0, is_above_ema, current_adx
    else:
        return 0, is_above_ema, current_adx


def detect_regime():
    print(
        f"############################## STARTED AT: {datetime.now()} ##############################"
    )

    COINS = []
    with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
        COINS = json.load(f)["bullish_regime"]["coins"].keys()

    total_pro_bullish = 0
    total_above_ema = 0
    total_adx = 0

    for coin in COINS:
        pro_bullish, above_ema, adx = evaluate_coin_market_regime(coin)

        total_pro_bullish += pro_bullish
        total_above_ema += int(above_ema)
        total_adx += adx

    # Calculate exact breadth percentage
    bullish_percentage = float((total_pro_bullish / len(COINS)) * 100.0)
    average_above_ema = float(total_above_ema / len(COINS) * 100)
    average_adx = float(total_adx / len(COINS))

    print(
        f"\nMarket Statistics:\nPro Bullish: {bullish_percentage:.2f}%\nAverage Above EMA: {average_above_ema:.2f}%\nAverage ADX: {average_adx:.2f}\n"
    )

    regime = "stagnant_regime"
    if bullish_percentage >= 95.0:
        regime = "overheated_regime"
    elif bullish_percentage >= 60.0:
        regime = "bullish_regime"

    database_url = os.getenv("DATABASE_URL")
    with psycopg2.connect(database_url) as conn:
        with conn.cursor() as con:
            con.execute(
                "INSERT INTO regime (current_regime, pro_bullish_percent, average_above_ema, average_adx) VALUES (%s, %s, %s, %s)",
                (
                    regime,
                    bullish_percentage,
                    average_above_ema,
                    average_adx,
                ),
            )


if __name__ == "__main__":
    detected_regime = detect_regime()
