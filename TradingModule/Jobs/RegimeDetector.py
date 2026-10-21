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
import time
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

    last_5_days = df.iloc[-5:]
    daily_results = []

    for _, row in last_5_days.iterrows():
        is_above_ema = row["close"] > row["EMA_50"]
        is_trending = row["adx"] >= 25
        is_bullish_momentum = row["plus_di"] > row["minus_di"]
        is_bearish_momentum = row["minus_di"] > row["plus_di"]

        if is_above_ema and is_trending and is_bullish_momentum:
            daily_results.append((1, 0, int(is_above_ema), row["adx"]))
        elif not is_above_ema and is_trending and is_bearish_momentum:
            daily_results.append((0, 1, int(is_above_ema), row["adx"]))
        else:
            daily_results.append((0, 0, int(is_above_ema), row["adx"]))

    return daily_results


def detect_regime():
    start = time.perf_counter()

    print(
        f"################################## STARTED AT: {datetime.now()} ##################################\n"
    )

    with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
        COINS = list(json.load(f)["bullish_regime"]["coins"].keys())

    # Initialize tracking dictionaries for the last 5 days
    daily_totals = [
        {"bullish": 0, "bearish": 0, "above_ema": 0, "adx": 0.0} for _ in range(5)
    ]

    for coin in COINS:
        coin_results = evaluate_coin_market_regime(coin)
        for i in range(5):
            daily_totals[i]["bullish"] += coin_results[i][0]
            daily_totals[i]["bearish"] += coin_results[i][1]
            daily_totals[i]["above_ema"] += coin_results[i][2]
            daily_totals[i]["adx"] += coin_results[i][3]

    coin_count = len(COINS)
    raw_regimes_history = []

    # Calculate the raw breadth regime for each of the 5 days
    for day in daily_totals:
        bull_pct = (day["bullish"] / coin_count) * 100.0
        bear_pct = (day["bearish"] / coin_count) * 100.0

        if bull_pct >= 95.0:
            raw_regimes_history.append("overheated_regime")
        elif bull_pct >= 60.0:
            raw_regimes_history.append("bullish_regime")
        elif bear_pct >= 60.0:
            raw_regimes_history.append("bearish_regime")
        else:
            raw_regimes_history.append("stagnant_regime")

    confirmed_state = "stagnant_regime"
    for i in range(2, 5):
        current_raw = raw_regimes_history[i]
        prev_1 = raw_regimes_history[i - 1]
        prev_2 = raw_regimes_history[i - 2]

        # Rule 1: Upgrade requires 3 consecutive days of agreement
        if current_raw in ["bullish_regime", "bearish_regime", "overheated_regime"]:
            if current_raw == prev_1 and current_raw == prev_2:
                confirmed_state = current_raw

        # Rule 2: Downgrade to stagnant is forgiving (requires only 2 days of break)
        elif current_raw == "stagnant_regime":
            if prev_1 == "stagnant_regime":
                confirmed_state = "stagnant_regime"

    daily_stats = []
    for index, data in enumerate(daily_totals):
        bullish_pct = (data["bullish"] / coin_count) * 100.0
        bearish_pct = (data["bearish"] / coin_count) * 100.0
        above_ema_pct = (data["above_ema"] / coin_count) * 100.0
        adx_pct = data["adx"] / coin_count

        daily_stats.append(
            f"FOR DAY {index}: Bullish coins %: {bullish_pct} / Bearish coins %: {bearish_pct} / Above EMA %: {above_ema_pct} / Average ADX: {adx_pct}"
        )

    print("\n".join(daily_stats))

    regime_history = ", ".join(raw_regimes_history)
    print(f"\nRaw 5-Day History: {regime_history}")

    print(f"\nFinal State Machine Output: {confirmed_state}\n")

    # Today's final metrics for the database insert
    today_bull_pct = (daily_totals[4]["bullish"] / coin_count) * 100.0
    today_bear_pct = (daily_totals[4]["bearish"] / coin_count) * 100.0
    today_ema_pct = (daily_totals[4]["above_ema"] / coin_count) * 100.0
    today_avg_adx = daily_totals[4]["adx"] / coin_count

    database_url = os.getenv("DATABASE_URL")
    with psycopg2.connect(database_url) as conn:
        with conn.cursor() as con:
            con.execute(
                "INSERT INTO regime (current_regime, pro_bullish_percent, pro_bearish_percent, average_above_ema, average_adx) VALUES (%s, %s, %s, %s, %s)",
                (
                    confirmed_state,
                    today_bull_pct,
                    today_bear_pct,
                    today_ema_pct,
                    today_avg_adx,
                ),
            )

    end = time.perf_counter()

    print(
        f"############################## ENDED AT: {datetime.now()} IN {end - start:.2f}s ##############################\n"
    )


if __name__ == "__main__":
    detect_regime()
