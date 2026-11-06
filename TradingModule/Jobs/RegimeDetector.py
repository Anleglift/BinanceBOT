from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR)) if str(ROOT_DIR) not in sys.path else None

from dotenv import load_dotenv
from datetime import datetime
import pandas as pd
import numpy as np
import psycopg2
import aiohttp
import asyncio
import time
import json
import os

load_dotenv()


async def fetch_binance_klines(session, symbol="BTCUSDT", interval="6h", limit=1000):
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit={limit}"
    async with session.get(url) as response:
        data = await response.json()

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

    df["close"] = df["close"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["open"] = df["open"].astype(float)
    df["quote_volume"] = df["quote_asset_volume"].astype(float)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms")

    return df[["timestamp", "open", "high", "low", "close", "quote_volume"]]


def calculate_ema(df, period=50):
    df["EMA_50"] = df["close"].ewm(span=period, adjust=False).mean()
    return df


def calculate_adx(df, period=14):
    df = df.copy()

    df["up_move"] = df["high"] - df["high"].shift(1)
    df["down_move"] = df["low"].shift(1) - df["low"]

    df["plus_dm"] = np.where(
        (df["up_move"] > df["down_move"]) & (df["up_move"] > 0), df["up_move"], 0.0
    )
    df["minus_dm"] = np.where(
        (df["down_move"] > df["up_move"]) & (df["down_move"] > 0), df["down_move"], 0.0
    )

    df["hl"] = df["high"] - df["low"]
    df["hc"] = np.abs(df["high"] - df["close"].shift(1))
    df["lc"] = np.abs(df["low"] - df["close"].shift(1))
    df["tr"] = df[["hl", "hc", "lc"]].max(axis=1)

    alpha = 1.0 / period
    df["tr_smooth"] = df["tr"].ewm(alpha=alpha, adjust=False).mean()
    df["plus_dm_smooth"] = df["plus_dm"].ewm(alpha=alpha, adjust=False).mean()
    df["minus_dm_smooth"] = df["minus_dm"].ewm(alpha=alpha, adjust=False).mean()

    df["plus_di"] = (df["plus_dm_smooth"] / df["tr_smooth"]) * 100.0
    df["minus_di"] = (df["minus_dm_smooth"] / df["tr_smooth"]) * 100.0

    df["dx"] = (
        np.abs(df["plus_di"] - df["minus_di"]) / (df["plus_di"] + df["minus_di"])
    ) * 100.0
    df["adx"] = df["dx"].ewm(alpha=alpha, adjust=False).mean()

    df["dynamic_adx_threshold"] = (
        df["adx"].rolling(window=112, min_periods=35).quantile(0.80).fillna(25)
    )

    return df


async def evaluate_coin_market_regime(session, symbol):
    df = await fetch_binance_klines(session, symbol=symbol, interval="6h", limit=1000)
    df = calculate_ema(df, period=50)
    df = calculate_adx(df, period=14)

    row = df.iloc[-1]

    is_above_ema = row["close"] > row["EMA_50"]
    dynamic_threshold = max(row["dynamic_adx_threshold"], 15.0)
    is_trending = row["adx"] >= dynamic_threshold

    is_bullish_momentum = row["plus_di"] > row["minus_di"]
    is_bearish_momentum = row["minus_di"] > row["plus_di"]

    q_vol = row["quote_volume"]

    result = {
        "bull_vol": 0.0,
        "bear_vol": 0.0,
        "ema_vol": q_vol if is_above_ema else 0.0,
        "adx_weighted": row["adx"] * q_vol,
        "total_vol": q_vol,
        "adx_threshold": dynamic_threshold * q_vol,
    }

    if is_above_ema and is_trending and is_bullish_momentum:
        result["bull_vol"] = q_vol
    elif not is_above_ema and is_trending and is_bearish_momentum:
        result["bear_vol"] = q_vol

    return result


async def detect_regime_async():
    start = time.perf_counter()
    print(
        f"################################## STARTED AT: {datetime.now()} ##################################\n"
    )

    database_url = os.getenv("DATABASE_URL")

    db_history = []
    try:
        with psycopg2.connect(database_url) as conn:
            with conn.cursor() as con:
                con.execute("SELECT raw_regime FROM regime ORDER BY id DESC LIMIT 4")
                rows = con.fetchall()
                db_history = [row[0] for row in reversed(rows)]
    except Exception as e:
        print(f"Database fetch error: {e}")

    if len(db_history) < 4:
        db_history = ["stagnant_regime"] * (4 - len(db_history)) + db_history

    with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
        COINS = list(json.load(f)["bullish_regime"]["coins"].keys())

    current_period_totals = {
        "bull_vol": 0.0,
        "bear_vol": 0.0,
        "ema_vol": 0.0,
        "adx_weighted": 0.0,
        "total_vol": 0.0,
        "adx_threshold": 0.0,
    }

    async with aiohttp.ClientSession() as session:
        tasks = [evaluate_coin_market_regime(session, coin) for coin in COINS]
        all_results = await asyncio.gather(*tasks)

    for coin_result in all_results:
        current_period_totals["bull_vol"] += coin_result["bull_vol"]
        current_period_totals["bear_vol"] += coin_result["bear_vol"]

        current_period_totals["ema_vol"] += coin_result["ema_vol"]

        current_period_totals["adx_weighted"] += coin_result["adx_weighted"]
        current_period_totals["adx_threshold"] += coin_result["adx_threshold"]

        current_period_totals["total_vol"] += coin_result["total_vol"]

    total_v = (
        current_period_totals["total_vol"]
        if current_period_totals["total_vol"] > 0
        else 1
    )
    bull_pct = (current_period_totals["bull_vol"] / total_v) * 100.0
    bear_pct = (current_period_totals["bear_vol"] / total_v) * 100.0

    new_raw_regime = "stagnant_regime"
    if bull_pct >= 95.0:
        new_raw_regime = "overheated_regime"
    elif bull_pct >= 60.0:
        new_raw_regime = "bullish_regime"
    elif bear_pct >= 60.0:
        new_raw_regime = "bearish_regime"

    raw_regimes_history = db_history + [new_raw_regime]

    confirmed_state = "stagnant_regime"
    for i in range(2, 5):
        current_raw = raw_regimes_history[i]
        prev_1 = raw_regimes_history[i - 1]
        prev_2 = raw_regimes_history[i - 2]

        if current_raw in ["bullish_regime", "bearish_regime", "overheated_regime"]:
            if current_raw == prev_1 and current_raw == prev_2:
                confirmed_state = current_raw
        elif current_raw == "stagnant_regime":
            if prev_1 == "stagnant_regime":
                confirmed_state = "stagnant_regime"

    above_ema_pct = (current_period_totals["ema_vol"] / total_v) * 100.0
    adx_avg = current_period_totals["adx_weighted"] / total_v
    adx_avg_threshold = current_period_totals["adx_threshold"] / total_v

    print(
        f"FOR CURRENT PERIOD: Bullish Vol %: {bull_pct:.2f} / Bearish Vol %: {bear_pct:.2f} / Above EMA Vol %: {above_ema_pct:.2f} / Average ADX: {adx_avg:.2f} / Average ADX threshold: {adx_avg_threshold:.2f}"
    )

    regime_history_str = ", ".join(raw_regimes_history)
    print(f"\nRaw 5-Period History (4 DB + 1 Live): {regime_history_str}")
    print(f"\nFinal State Machine Output: {confirmed_state}\n")

    with psycopg2.connect(database_url) as conn:
        with conn.cursor() as con:
            con.execute(
                "INSERT INTO regime (current_regime, raw_regime, pro_bullish_percent, pro_bearish_percent, average_above_ema, average_adx, average_adx_threshold) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (
                    confirmed_state,
                    new_raw_regime,
                    float(bull_pct),
                    float(bear_pct),
                    float(above_ema_pct),
                    float(adx_avg),
                    float(adx_avg_threshold),
                ),
            )

    end = time.perf_counter()
    print(
        f"############################## ENDED AT: {datetime.now()} IN {end - start:.2f}s ##############################\n"
    )


if __name__ == "__main__":
    asyncio.run(detect_regime_async())
