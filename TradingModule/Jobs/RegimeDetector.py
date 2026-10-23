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


async def fetch_binance_klines(session, symbol="BTCUSDT", interval="6h", limit=100):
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
    df = await fetch_binance_klines(session, symbol=symbol, interval="6h", limit=200)
    df = calculate_ema(df, period=50)
    df = calculate_adx(df, period=14)

    last_5_periods = df.iloc[-5:]
    period_results = []

    for _, row in last_5_periods.iterrows():
        is_above_ema = row["close"] > row["EMA_50"]

        dynamic_threshold = max(row["dynamic_adx_threshold"], 15.0)
        is_trending = row["adx"] >= dynamic_threshold

        is_bullish_momentum = row["plus_di"] > row["minus_di"]
        is_bearish_momentum = row["minus_di"] > row["plus_di"]

        q_vol = row["quote_volume"]

        if is_above_ema and is_trending and is_bullish_momentum:
            period_results.append(
                {
                    "bull_vol": q_vol,
                    "bear_vol": 0.0,
                    "ema_vol": q_vol if is_above_ema else 0.0,
                    "adx_weighted": row["adx"] * q_vol,
                    "total_vol": q_vol,
                    "adx_threshold": dynamic_threshold * q_vol,
                }
            )
        elif not is_above_ema and is_trending and is_bearish_momentum:
            period_results.append(
                {
                    "bull_vol": 0.0,
                    "bear_vol": q_vol,
                    "ema_vol": q_vol if is_above_ema else 0.0,
                    "adx_weighted": row["adx"] * q_vol,
                    "total_vol": q_vol,
                    "adx_threshold": dynamic_threshold * q_vol,
                }
            )
        else:
            period_results.append(
                {
                    "bull_vol": 0.0,
                    "bear_vol": 0.0,
                    "ema_vol": q_vol if is_above_ema else 0.0,
                    "adx_weighted": row["adx"] * q_vol,
                    "total_vol": q_vol,
                    "adx_threshold": dynamic_threshold * q_vol,
                }
            )

    return period_results


async def detect_regime_async():
    start = time.perf_counter()
    print(
        f"################################## STARTED AT: {datetime.now()} ##################################\n"
    )

    with open("TradingModule/Jobs/coins_regimes.json", "r") as f:
        COINS = list(json.load(f)["bullish_regime"]["coins"].keys())

    period_totals = [
        {
            "bull_vol": 0.0,
            "bear_vol": 0.0,
            "ema_vol": 0.0,
            "adx_weighted": 0.0,
            "total_vol": 0.0,
            "adx_threshold": 0.0,
        }
        for _ in range(5)
    ]

    async with aiohttp.ClientSession() as session:
        tasks = [evaluate_coin_market_regime(session, coin) for coin in COINS]
        all_results = await asyncio.gather(*tasks)

    for coin_results in all_results:
        for i in range(5):
            period_totals[i]["bull_vol"] += coin_results[i]["bull_vol"]
            period_totals[i]["bear_vol"] += coin_results[i]["bear_vol"]
            period_totals[i]["ema_vol"] += coin_results[i]["ema_vol"]
            period_totals[i]["adx_weighted"] += coin_results[i]["adx_weighted"]
            period_totals[i]["adx_threshold"] += coin_results[i]["adx_threshold"]
            period_totals[i]["total_vol"] += coin_results[i]["total_vol"]

    raw_regimes_history = []

    for period in period_totals:
        total_v = period["total_vol"] if period["total_vol"] > 0 else 1

        bull_pct = (period["bull_vol"] / total_v) * 100.0
        bear_pct = (period["bear_vol"] / total_v) * 100.0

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

        if current_raw in ["bullish_regime", "bearish_regime", "overheated_regime"]:
            if current_raw == prev_1 and current_raw == prev_2:
                confirmed_state = current_raw
        elif current_raw == "stagnant_regime":
            if prev_1 == "stagnant_regime":
                confirmed_state = "stagnant_regime"

    period_stats = []
    for index, data in enumerate(period_totals):
        total_v = data["total_vol"] if data["total_vol"] > 0 else 1
        bullish_pct = (data["bull_vol"] / total_v) * 100.0
        bearish_pct = (data["bear_vol"] / total_v) * 100.0
        above_ema_pct = (data["ema_vol"] / total_v) * 100.0
        adx_avg = data["adx_weighted"] / total_v
        adx_avg_threshold = data["adx_threshold"] / total_v

        period_stats.append(
            f"FOR PERIOD {index}: Bullish Vol %: {bullish_pct:.2f} / Bearish Vol %: {bearish_pct:.2f} / Above EMA Vol %: {above_ema_pct:.2f} / Average ADX: {adx_avg:.2f} / Average ADX threshold: {adx_avg_threshold:.2f}"
        )

    print("\n".join(period_stats))

    regime_history = ", ".join(raw_regimes_history)
    print(f"\nRaw 5-Period History: {regime_history}")
    print(f"\nFinal State Machine Output: {confirmed_state}\n")

    final_total_v = (
        period_totals[4]["total_vol"] if period_totals[4]["total_vol"] > 0 else 1
    )
    today_bull_pct = (period_totals[4]["bull_vol"] / final_total_v) * 100.0
    today_bear_pct = (period_totals[4]["bear_vol"] / final_total_v) * 100.0
    today_ema_pct = (period_totals[4]["ema_vol"] / final_total_v) * 100.0
    today_avg_adx = period_totals[4]["adx_weighted"] / final_total_v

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
    asyncio.run(detect_regime_async())
