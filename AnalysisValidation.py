from datetime import datetime, timedelta
from time import perf_counter
import pyarrow.parquet as pq
from pathlib import Path
import pandas as pd
import numpy as np

from HistoricalAnalysis import (
    SYMBOLS_ID,
    SIZE,
    INITIAL_MONEY,
    LoadWindowTrades,
    InitializeTradeState,
    ProcessTrades,
    CalculateMarkedPortfolio,
    AnalyzeTrades as SearchAnalyzeTrades,
    SLIPPAGE_RATES,
)

ID_SYMBOLS = {coin_id: symbol for symbol, coin_id in SYMBOLS_ID.items()}


def DetectTimestampUnit(timestamps):
    timestamps = np.asarray(timestamps)
    if not np.issubdtype(timestamps.dtype, np.number):
        return None
    finite = timestamps[np.isfinite(timestamps)]
    magnitude = float(np.median(np.abs(finite[: min(len(finite), 100000)])))
    if magnitude >= 1e17:
        return "ns"
    if magnitude >= 1e14:
        return "us"
    if magnitude >= 1e11:
        return "ms"
    return "s"


def DateToTimestampValue(Date, timestamps):
    timestamps = np.asarray(timestamps)
    boundary = np.datetime64(str(Date), "ns")
    if np.issubdtype(timestamps.dtype, np.datetime64):
        return boundary
    if np.issubdtype(timestamps.dtype, np.number):
        epoch = np.datetime64("1970-01-01T00:00:00", "ns")
        nanoseconds = int((boundary - epoch) / np.timedelta64(1, "ns"))
        divisor = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}[
            DetectTimestampUnit(timestamps)
        ]
        return nanoseconds / divisor
    return str(Date)


def BuildChronologicalChunks(timestamps, START_DATE, END_DATE):
    start_date, end_date = (
        datetime.strptime(START_DATE, "%Y-%m-%d").date(),
        datetime.strptime(END_DATE, "%Y-%m-%d").date(),
    )
    chunks, current_date = [], start_date

    while current_date <= end_date:
        next_date = current_date + timedelta(days=1)
        start_index = int(
            np.searchsorted(
                timestamps, DateToTimestampValue(current_date, timestamps), side="left"
            )
        )
        end_index = int(
            np.searchsorted(
                timestamps, DateToTimestampValue(next_date, timestamps), side="left"
            )
        )
        if end_index > start_index:
            chunks.append((start_index, end_index, np.datetime64(current_date, "D")))
        current_date = next_date
    return chunks


def BuildSnapshot(state, Date, SD, GD, GI, MIN_MC, MAX_MC, crashing_counter):
    final_money = CalculateMarkedPortfolio(state)
    initialized = state["initialized"]
    phase = state["phase"]

    active_coin_count = int(np.sum(initialized))
    open_position_count = int(np.sum((phase == 2) & initialized))
    total_trade_count = int(np.sum(state["change_count"][initialized]))

    if active_coin_count > 0:
        total_portfolio = float(np.sum(final_money[initialized]))
        starting_capital = float(INITIAL_MONEY * active_coin_count)
        total_profit_percent = float(
            (total_portfolio - starting_capital) / starting_capital * 100.0
        )
        open_position_rate = float(open_position_count / active_coin_count * 100.0)
    else:
        total_portfolio = starting_capital = total_profit_percent = (
            open_position_rate
        ) = 0.0

    max_drawdown = float(state["portfolio_metrics"][2] * 100.0)

    n = state["trade_metrics"][0]
    mean_ret = state["trade_metrics"][1]
    variance = state["trade_metrics"][2] / (n - 1) if n > 1 else 0.0
    sharpe = float(mean_ret / np.sqrt(variance)) if variance > 0 else 0.0

    summary = {
        "Date": str(Date),
        "SD": float(SD),
        "GD": float(GD),
        "GI": float(GI),
        "MIN_MC": int(MIN_MC),
        "MAX_MC": int(MAX_MC),
        "Total_Portfolio": total_portfolio,
        "Total_Profit_Percent": total_profit_percent,
        "Max_Drawdown_Percent": max_drawdown,
        "Sharpe_Ratio": sharpe,
        "Open_Position_Count": open_position_count,
        "Open_Position_Rate": open_position_rate,
        "Total_Trade_Count": total_trade_count,
        "Market_Crash_Count": int(crashing_counter),
    }

    coin_rows = []
    for coin_id in range(SIZE):
        if not initialized[coin_id]:
            continue
        coin_rows.append(
            {
                "Date": str(Date),
                "Symbol": ID_SYMBOLS[coin_id],
                "ID": int(coin_id),
                "Final_Portfolio": float(final_money[coin_id]),
                "Open_Position": bool(phase[coin_id] == 2),
                "Last_Price": float(state["last_price"][coin_id]),
                "Trade_Count": int(state["change_count"][coin_id]),
            }
        )
    return summary, coin_rows


def CalculateMaximumDrawdown(summaries):
    if not summaries:
        return 0.0
    portfolios = np.asarray(
        [row["Total_Portfolio"] for row in summaries], dtype=np.float64
    )
    running_high = np.maximum.accumulate(portfolios)
    valid = running_high > 0.0
    drawdowns = np.zeros_like(portfolios)
    drawdowns[valid] = (portfolios[valid] / running_high[valid] - 1.0) * 100.0
    return float(np.min(drawdowns))


def PrepareValidationWindow(START_DATE, END_DATE):
    WINDOW_ID = f"S{START_DATE}E{END_DATE}"
    timestamps, prices, coins = LoadWindowTrades(WINDOW_ID, return_timestamps=True)
    chunks = BuildChronologicalChunks(timestamps, START_DATE, END_DATE)
    if len(chunks) == 0:
        raise RuntimeError(f"No historical observations were loaded for {WINDOW_ID}.")
    return {
        "Window_ID": WINDOW_ID,
        "START_DATE": START_DATE,
        "END_DATE": END_DATE,
        "timestamps": timestamps,
        "prices": prices,
        "coins": coins,
        "chunks": chunks,
    }


def VerifyAgainstSearchEngine(state, prices, coins, PARAMETERS):
    SD, GD, GI, MIN_MC, MAX_MC = PARAMETERS
    search_final_money, search_change_count, search_phase, search_initialized, _, _ = (
        SearchAnalyzeTrades(
            prices, coins, float(SD), float(GD), float(GI), int(MIN_MC), int(MAX_MC)
        )
    )
    validation_final_money = CalculateMarkedPortfolio(state)

    same_money = np.allclose(
        validation_final_money,
        search_final_money,
        rtol=1e-12,
        atol=1e-10,
        equal_nan=True,
    )
    passed = (
        same_money
        and np.array_equal(state["change_count"], search_change_count)
        and np.array_equal(state["phase"], search_phase)
        and np.array_equal(state["initialized"], search_initialized)
    )

    if not passed:
        raise RuntimeError(
            "Validation does not reproduce the HistoricalAnalysis search engine."
        )
    search_profit = (
        float(
            np.mean(
                (search_final_money[search_initialized] - INITIAL_MONEY)
                / INITIAL_MONEY
                * 100.0
            )
        )
        if np.any(search_initialized)
        else 0.0
    )
    return search_profit


def AnalyzePreparedWindow(
    PARAMETERS, prepared, VERIFY_PARITY=False, SAVE_COIN_HISTORY=True
):
    start = perf_counter()
    SD, GD, GI, MIN_MC, MAX_MC = PARAMETERS
    prices, coins, chunks, WINDOW_ID, START_DATE, END_DATE = (
        prepared["prices"],
        prepared["coins"],
        prepared["chunks"],
        prepared["Window_ID"],
        prepared["START_DATE"],
        prepared["END_DATE"],
    )

    state = InitializeTradeState()
    crashing_counter = 0
    daily_summaries, daily_coin_rows = [], []

    for i, (chunk_start, chunk_end, Date) in enumerate(chunks, start=1):
        crashing_counter = ProcessTrades(
            prices[chunk_start:chunk_end],
            coins[chunk_start:chunk_end],
            float(SD),
            float(GD),
            float(GI),
            int(MIN_MC),
            int(MAX_MC),
            state["phase"],
            state["reference"],
            state["lowest"],
            state["highest"],
            state["money"],
            state["shares"],
            state["last_price"],
            state["change_count"],
            state["initialized"],
            state["market_reference"],
            state["market_lowest"],
            state["market_crashing"],
            crashing_counter,
            SLIPPAGE_RATES,
            state["pending_action"],
            state["entry_cost"],
            state["portfolio_metrics"],
            state["trade_metrics"],
        )

        summary, coin_rows = BuildSnapshot(
            state, Date, SD, GD, GI, MIN_MC, MAX_MC, crashing_counter
        )
        daily_summaries.append(summary)
        if SAVE_COIN_HISTORY:
            daily_coin_rows.extend(coin_rows)

    search_profit = (
        VerifyAgainstSearchEngine(state, prices, coins, PARAMETERS)
        if VERIFY_PARITY
        else None
    )

    final_summary = daily_summaries[-1]
    maximum_drawdown = CalculateMaximumDrawdown(daily_summaries)
    final_summary["Max_Drawdown_Percent"] = maximum_drawdown

    output_folder = (
        Path("ValidationsResults")
        / WINDOW_ID
        / f"P{final_summary['Total_Profit_Percent']:.2f}_SD{float(SD):.2f}_GD{float(GD):.2f}_GI{float(GI):.2f}_MINMC{int(MIN_MC)}_MAXMC{int(MAX_MC)}"
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(daily_summaries)
    summary_df.to_parquet(output_folder / "Summary.parquet", index=False)

    coins_df = pd.DataFrame(daily_coin_rows)
    if SAVE_COIN_HISTORY:
        coins_df.to_parquet(output_folder / "Coins.parquet", index=False)
        final_coins_df = coins_df[coins_df["Date"] == str(chunks[-1][2])].copy()
        final_coins_df.to_parquet(output_folder / "FinalCoins.parquet", index=False)

    print(
        f"Validated Region {PARAMETERS} -> Profit: {final_summary['Total_Profit_Percent']:.2f}% | Max DD: {maximum_drawdown:.2f}%"
    )
    return summary_df, coins_df, state


def AnalyzeWindow(
    PARAMETERS, START_DATE, END_DATE, VERIFY_PARITY=True, SAVE_COIN_HISTORY=True
):
    return AnalyzePreparedWindow(
        PARAMETERS=PARAMETERS,
        prepared=PrepareValidationWindow(START_DATE, END_DATE),
        VERIFY_PARITY=VERIFY_PARITY,
        SAVE_COIN_HISTORY=SAVE_COIN_HISTORY,
    )


if __name__ == "__main__":
    REGIONS_FILE = Path("TempFiles/Detailed_PromisingRegions5D.parquet")
    START_DATE, END_DATE = "2025-11-20", "2026-02-20"
    REPRESENTATIVE = "CENTER"
    VERIFY_FIRST_REGION, SAVE_COIN_HISTORY = True, True

    database = pq.read_table(REGIONS_FILE).to_pandas()
    prefix = REPRESENTATIVE.upper()
    prepared = PrepareValidationWindow(START_DATE, END_DATE)

    for i in range(len(database)):
        AnalyzePreparedWindow(
            PARAMETERS=(
                database[f"{prefix}_SD"].iloc[i],
                database[f"{prefix}_GD"].iloc[i],
                database[f"{prefix}_GI"].iloc[i],
                database[f"{prefix}_MIN_MC"].iloc[i],
                database[f"{prefix}_MAX_MC"].iloc[i],
            ),
            prepared=prepared,
            VERIFY_PARITY=(VERIFY_FIRST_REGION and i == 0),
            SAVE_COIN_HISTORY=SAVE_COIN_HISTORY,
        )
