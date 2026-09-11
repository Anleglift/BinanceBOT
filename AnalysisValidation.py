from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

from numba import njit
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

SYMBOLS_ID = {
    "BTCUSDT": 0,
    "ETHUSDT": 1,
    "BNBUSDT": 2,
    "XRPUSDT": 3,
    "LTCUSDT": 4,
    "SOLUSDT": 5,
    "AVAXUSDT": 6,
    "LINKUSDT": 7,
    "ADAUSDT": 8,
    "DOTUSDT": 9,
    "NEARUSDT": 10,
    "UNIUSDT": 11,
    "AAVEUSDT": 12,
    "SUIUSDT": 13,
    "APTUSDT": 14,
    "DOGEUSDT": 15,
    "SHIBUSDT": 16,
    "PEPEUSDT": 17,
    "WIFUSDT": 18,
    "BONKUSDT": 19,
    "FLOKIUSDT": 20,
    "ORDIUSDT": 21,
    "JUPUSDT": 22,
    "ENAUSDT": 23,
    "PENDLEUSDT": 24,
    "WLDUSDT": 25,
    "TAOUSDT": 26,
    "RUNEUSDT": 27,
    "INJUSDT": 28,
}

ID_SYMBOLS = {coin_id: symbol for symbol, coin_id in SYMBOLS_ID.items()}
SIZE = len(SYMBOLS_ID)
INITIAL_MONEY = 500.0
TRADING_FEE = 0.00150


def InitializeAnalysisState():
    return {
        "phase": np.zeros(SIZE, dtype=np.int8),
        "reference": np.zeros(SIZE, dtype=np.float64),
        "lowest": np.zeros(SIZE, dtype=np.float64),
        "highest": np.zeros(SIZE, dtype=np.float64),
        "money": np.full(SIZE, INITIAL_MONEY, dtype=np.float64),
        "last_money": np.full(SIZE, INITIAL_MONEY, dtype=np.float64),
        "shares": np.zeros(SIZE, dtype=np.float64),
        "last_price": np.zeros(SIZE, dtype=np.float64),
        "change_count": np.zeros(SIZE, dtype=np.int32),
        "initialized": np.zeros(SIZE, dtype=np.bool_),
        "market_reference": np.zeros(SIZE, dtype=np.float64),
        "market_lowest": np.zeros(SIZE, dtype=np.float64),
        "market_crashing": np.zeros(SIZE, dtype=np.bool_),
    }


@njit(cache=True)
def AnalyzeTrades(
    prices,
    coins,
    SD,
    GD,
    GI,
    MIN_MC,
    MAX_MC,
    phase,
    reference,
    lowest,
    highest,
    money,
    last_money,
    shares,
    last_price,
    change_count,
    initialized,
    market_reference,
    market_lowest,
    market_crashing,
    crashing_counter,
):
    for i in range(len(prices)):
        coin = coins[i]
        price = prices[i]

        last_price[coin] = price

        # First observation ever for this coin across the ENTIRE validation.
        if not initialized[coin]:
            reference[coin] = price
            lowest[coin] = price
            highest[coin] = price

            market_reference[coin] = price
            market_lowest[coin] = price

            initialized[coin] = True
            continue

        market_crash_count = crashing_counter

        if not market_crashing[coin]:
            # Track the latest/highest market reference for this coin.
            if price > market_reference[coin]:
                market_reference[coin] = price

            market_change = (
                (price - market_reference[coin]) / market_reference[coin] * 100.0
            )

            # Coin enters the market-crashing set.
            if market_change <= -SD:
                market_crashing[coin] = True
                market_lowest[coin] = price
                crashing_counter += 1

            market_crash_count = crashing_counter

        else:
            # Track the lowest point reached while this coin is crashing.
            if price < market_lowest[coin]:
                market_lowest[coin] = price

            market_rebound = (price - market_lowest[coin]) / market_lowest[coin] * 100.0

            if market_rebound >= GI:
                market_crash_count = crashing_counter

                market_crashing[coin] = False
                crashing_counter -= 1

                # Begin a fresh market cycle from the recovery price.
                market_reference[coin] = price
                market_lowest[coin] = price

            else:
                market_crash_count = crashing_counter

        if phase[coin] == 0:
            if price > reference[coin]:
                reference[coin] = price

            change = (price - reference[coin]) / reference[coin] * 100.0

            if change <= -SD:
                lowest[coin] = price
                phase[coin] = 1

        elif phase[coin] == 1:
            if price < lowest[coin]:
                lowest[coin] = price

            change = (price - lowest[coin]) / lowest[coin] * 100.0

            if change >= GI:
                should_buy = MIN_MC <= market_crash_count <= MAX_MC

                if should_buy:
                    shares[coin] = money[coin] * (1.0 - TRADING_FEE) / price

                    highest[coin] = price
                    phase[coin] = 2

                else:
                    reference[coin] = price
                    lowest[coin] = price
                    highest[coin] = price
                    phase[coin] = 0

        else:  # phase == 2
            if price > highest[coin]:
                highest[coin] = price

            change = (price - highest[coin]) / highest[coin] * 100.0

            if change <= -GD:
                money[coin] = shares[coin] * price * (1.0 - TRADING_FEE)

                last_money[coin] = money[coin]
                change_count[coin] += 1

                reference[coin] = price
                lowest[coin] = price
                highest[coin] = price
                shares[coin] = 0.0
                phase[coin] = 0

    return crashing_counter


def CalculateMarkedPortfolio(state):
    final_money = state["money"].copy()
    open_positions = (state["phase"] == 2) & state["initialized"]
    final_money[open_positions] = (
        state["shares"][open_positions] * state["last_price"][open_positions]
    )

    return final_money


def BuildSnapshot(state, Date, SD, GD, GI, MIN_MC, MAX_MC, crashing_counter):
    final_money = CalculateMarkedPortfolio(state)
    initialized = state["initialized"]
    phase = state["phase"]

    active_coin_count = int(np.sum(initialized))
    open_position_count = int(np.sum((phase == 2) & initialized))
    total_trade_count = int(np.sum(state["change_count"][initialized]))

    if active_coin_count > 0:
        average_profit = float(
            np.mean((final_money[initialized] - INITIAL_MONEY) / INITIAL_MONEY * 100.0)
        )

        total_portfolio = float(np.sum(final_money[initialized]))
        starting_capital = float(INITIAL_MONEY * active_coin_count)
        total_profit_percent = float(
            (total_portfolio - starting_capital) / starting_capital * 100.0
        )

        open_position_rate = float(open_position_count / active_coin_count * 100.0)
    else:
        average_profit = 0.0
        total_portfolio = 0.0
        starting_capital = 0.0
        total_profit_percent = 0.0
        open_position_rate = 0.0

    summary = {
        "Date": str(Date),
        "SD": float(SD),
        "GD": float(GD),
        "GI": float(GI),
        "MIN_MC": int(MIN_MC),
        "MAX_MC": int(MAX_MC),
        "Average_Profit": average_profit,
        "Total_Portfolio": total_portfolio,
        "Starting_Capital": starting_capital,
        "Total_Profit_Percent": total_profit_percent,
        "Open_Position_Count": open_position_count,
        "Open_Position_Rate": open_position_rate,
        "Total_Trade_Count": total_trade_count,
        "Active_Coin_Count": active_coin_count,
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
                "Realized_Money": float(state["money"][coin_id]),
                "Open_Position": bool(phase[coin_id] == 2),
                "Shares": float(state["shares"][coin_id]),
                "Last_Price": float(state["last_price"][coin_id]),
                "Trade_Count": int(state["change_count"][coin_id]),
                "Market_Crashing": bool(state["market_crashing"][coin_id]),
            }
        )

    return summary, coin_rows


def LoadDayTrades(Date):
    day_folder = Path("HistoricalTrades") / str(Date)
    if not day_folder.exists():
        raise FileNotFoundError(f"Historical data folder does not exist: {day_folder}")
    parquet_files = sorted(day_folder.glob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in: {day_folder}")

    coins_trades = []
    for file in parquet_files:
        coin_name = file.name.split("_")[0]

        if coin_name not in SYMBOLS_ID:
            continue

        table = pq.read_table(file)
        database = table.to_pandas()

        if "timestamp" not in database.columns:
            raise ValueError(f"Missing 'timestamp' column in {file}")
        if "price" not in database.columns:
            raise ValueError(f"Missing 'price' column in {file}")

        database = database[["timestamp", "price"]].copy()
        database["coin_id"] = SYMBOLS_ID[coin_name]

        coins_trades.append(database)

    if not coins_trades:
        raise RuntimeError(f"No recognized symbol files found in {day_folder}")

    coins_trades = pd.concat(
        coins_trades,
        ignore_index=True,
    )

    coins_trades = coins_trades.sort_values(
        ["timestamp", "coin_id"],
        kind="mergesort",
    )

    prices = coins_trades["price"].to_numpy(dtype=np.float64)
    coins = coins_trades["coin_id"].to_numpy(dtype=np.int8)

    return prices, coins


def AnalyzeWindow(
    PARAMETERS,
    START_DATE,
    END_DATE,
):
    start = perf_counter()

    SD, GD, GI, MIN_MC, MAX_MC = PARAMETERS

    start_date = datetime.strptime(
        START_DATE,
        "%Y-%m-%d",
    ).date()
    end_date = datetime.strptime(
        END_DATE,
        "%Y-%m-%d",
    ).date()

    Dates = []
    current_date = start_date
    while current_date <= end_date:
        Dates.append(current_date)
        current_date += timedelta(days=1)

    state = InitializeAnalysisState()
    crashing_counter = 0

    daily_summaries = []
    daily_coin_rows = []

    Total = len(Dates)

    for i, Date in enumerate(Dates, start=1):
        prices, coins = LoadDayTrades(Date)

        crashing_counter = AnalyzeTrades(
            prices,
            coins,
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
            state["last_money"],
            state["shares"],
            state["last_price"],
            state["change_count"],
            state["initialized"],
            state["market_reference"],
            state["market_lowest"],
            state["market_crashing"],
            crashing_counter,
        )

        summary, coin_rows = BuildSnapshot(
            state,
            Date,
            SD,
            GD,
            GI,
            MIN_MC,
            MAX_MC,
            crashing_counter,
        )

        daily_summaries.append(summary)
        daily_coin_rows.extend(coin_rows)

        elapsed = perf_counter() - start
        speed = i / elapsed if elapsed > 0 else 0.0
        remaining = (Total - i) / speed if speed > 0 else 0.0

        print(
            f"{i:,}/{Total:,} "
            f"({i / Total * 100.0:.2f}%) | "
            f"{Date} | "
            f"Portfolio: {summary['Total_Portfolio']:.2f} | "
            f"Profit: {summary['Total_Profit_Percent']:.4f}% | "
            f"Open: {summary['Open_Position_Count']} | "
            f"Trades: {summary['Total_Trade_Count']} | "
            f"ETA: {remaining / 60.0:.1f} min"
        )

    output_folder = (
        Path("ValidationsResults")
        / f"S{START_DATE}E{END_DATE}"
        / f"P{summary['Total_Profit_Percent']:.2f}_SD{SD:.2f}_GI{GI:.2f}_GD{GD:.2f}"
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(daily_summaries)
    summary_path = output_folder / "Summary.parquet"
    summary_df.to_parquet(summary_path, index=False)

    # Save per-coin state for every daily snapshot as a separate long table.
    coins_df = pd.DataFrame(daily_coin_rows)
    coins_path = output_folder / "Coins.parquet"
    coins_df.to_parquet(coins_path, index=False)

    # Save the final per-coin state separately for convenient inspection.
    if daily_coin_rows:
        final_date_string = str(Dates[-1])
        final_coins_df = coins_df[coins_df["Date"] == final_date_string].copy()
    else:
        final_coins_df = pd.DataFrame()

    final_coins_path = output_folder / "FinalCoins.parquet"
    final_coins_df.to_parquet(final_coins_path, index=False)

    final_summary = daily_summaries[-1]

    print()
    print("=" * 72)
    print("CONTINUOUS VALIDATION FINISHED")
    print("=" * 72)
    print(f"Period: {START_DATE} -> {END_DATE}")
    print(
        "Parameters: "
        f"SD={SD}, GD={GD}, GI={GI}, "
        f"MIN_MC={MIN_MC}, MAX_MC={MAX_MC}"
    )
    print(f"Final portfolio: " f"{final_summary['Total_Portfolio']:.2f}")
    print(f"Final return: " f"{final_summary['Total_Profit_Percent']:.4f}%")
    print(f"Average per-coin return: " f"{final_summary['Average_Profit']:.4f}%")
    print(f"Open positions: " f"{final_summary['Open_Position_Count']}")
    print(f"Completed trades: " f"{final_summary['Total_Trade_Count']}")
    print(f"Daily results: {summary_path}")
    print(f"Daily coin states: {coins_path}")
    print(f"Final coin states: {final_coins_path}")
    print(f"Finished in: " f"{perf_counter() - start:.2f} seconds")

    return summary_df, coins_df, state


if __name__ == "__main__":

    table = pq.read_table("TempFiles/Coarse_PromisingRegions5D.parquet")
    database = table.to_pandas()

    for i in range(len(database["Region"])):
        AnalyzeWindow(
            PARAMETERS=(
                database["SD_MIN"][i],
                database["GD_MIN"][i],
                database["GI_MIN"][i],
                database["MIN_MC_MIN"][i],
                database["MAX_MC_MIN"][i],
            ),
            START_DATE="2026-07-06",
            END_DATE="2026-08-19",
        )
