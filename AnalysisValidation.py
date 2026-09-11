from datetime import datetime, timedelta
from pathlib import Path
from time import perf_counter

import pandas as pd
import numpy as np
import pyarrow.parquet as pq

from HistoricalAnalysis import (
    SYMBOLS_ID,
    SIZE,
    INITIAL_MONEY,
    LoadWindowTrades,
    InitializeTradeState,
    ProcessTrades,
    CalculateMarkedPortfolio,
    AnalyzeTrades as SearchAnalyzeTrades,
)

ID_SYMBOLS = {coin_id: symbol for symbol, coin_id in SYMBOLS_ID.items()}


#################################### TIMESTAMP HELPERS ##############################################
# The complete validation window is loaded and globally sorted ONCE.
#
# Every strategy is then replayed on the exact same in-memory arrays.
#
# This avoids re-reading / concatenating / sorting ~29 million observations for every region.
####################################################################################################


def DetectTimestampUnit(
    timestamps,
):
    timestamps = np.asarray(timestamps)

    if not np.issubdtype(
        timestamps.dtype,
        np.number,
    ):
        return None

    finite = timestamps[np.isfinite(timestamps)]

    if len(finite) == 0:
        raise ValueError("No finite timestamps were found.")

    sample = finite[
        : min(
            len(finite),
            100000,
        )
    ]

    magnitude = float(np.median(np.abs(sample)))

    if magnitude >= 1e17:
        return "ns"

    if magnitude >= 1e14:
        return "us"

    if magnitude >= 1e11:
        return "ms"

    return "s"


def DateToTimestampValue(
    Date,
    timestamps,
):
    """
    Convert one midnight boundary into the same representation used by timestamps.
    """

    timestamps = np.asarray(timestamps)

    boundary = np.datetime64(
        str(Date),
        "ns",
    )

    if np.issubdtype(
        timestamps.dtype,
        np.datetime64,
    ):
        return boundary

    if np.issubdtype(
        timestamps.dtype,
        np.number,
    ):
        unit = DetectTimestampUnit(timestamps)

        epoch = np.datetime64(
            "1970-01-01T00:00:00",
            "ns",
        )

        nanoseconds = int(
            (boundary - epoch)
            / np.timedelta64(
                1,
                "ns",
            )
        )

        divisor = {
            "s": 1_000_000_000,
            "ms": 1_000_000,
            "us": 1_000,
            "ns": 1,
        }[unit]

        return nanoseconds / divisor

    ################################
    # STRING / OBJECT TIMESTAMP    #
    ################################

    # This is only a defensive fallback. HistoricalAnalysis.LoadWindowTrades()
    # should already normalize returned timestamps to datetime64[ns].
    boundary_string = str(Date)

    return boundary_string


def BuildChronologicalChunks(
    timestamps,
    START_DATE,
    END_DATE,
):
    """
    Find daily slices using np.searchsorted.

    No 29-million-element day-key array is created.
    """

    start_date = datetime.strptime(
        START_DATE,
        "%Y-%m-%d",
    ).date()

    end_date = datetime.strptime(
        END_DATE,
        "%Y-%m-%d",
    ).date()

    chunks = []

    current_date = start_date

    while current_date <= end_date:
        next_date = current_date + timedelta(days=1)

        start_value = DateToTimestampValue(
            current_date,
            timestamps,
        )

        end_value = DateToTimestampValue(
            next_date,
            timestamps,
        )

        start_index = int(
            np.searchsorted(
                timestamps,
                start_value,
                side="left",
            )
        )

        end_index = int(
            np.searchsorted(
                timestamps,
                end_value,
                side="left",
            )
        )

        if end_index > start_index:
            chunks.append(
                (
                    start_index,
                    end_index,
                    np.datetime64(
                        current_date,
                        "D",
                    ),
                )
            )

        current_date = next_date

    return chunks


#################################### SNAPSHOT CALCULATION ###########################################


def BuildSnapshot(
    state,
    Date,
    SD,
    GD,
    GI,
    MIN_MC,
    MAX_MC,
    crashing_counter,
):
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

    return (
        summary,
        coin_rows,
    )


def CalculateMaximumDrawdown(
    summaries,
):
    """
    Calculate maximum drawdown from the daily marked portfolio snapshots.
    """

    if not summaries:
        return 0.0

    portfolios = np.asarray(
        [row["Total_Portfolio"] for row in summaries],
        dtype=np.float64,
    )

    running_high = np.maximum.accumulate(portfolios)

    valid = running_high > 0.0

    drawdowns = np.zeros_like(portfolios)

    drawdowns[valid] = (portfolios[valid] / running_high[valid] - 1.0) * 100.0

    return float(np.min(drawdowns))


#################################### PREPARE WINDOW ONCE ############################################


def PrepareValidationWindow(
    START_DATE,
    END_DATE,
):
    load_start = perf_counter()

    WINDOW_ID = f"S{START_DATE}" f"E{END_DATE}"

    #######################################################
    # LOAD THE EXACT SAME STREAM AS HISTORICAL ANALYSIS   #
    #######################################################

    timestamps, prices, coins = LoadWindowTrades(
        WINDOW_ID,
        return_timestamps=True,
    )

    chunks = BuildChronologicalChunks(
        timestamps,
        START_DATE,
        END_DATE,
    )

    if len(chunks) == 0:
        raise RuntimeError(f"No historical observations were loaded for {WINDOW_ID}.")

    print()
    print("=" * 72)
    print("CANONICAL INPUT STREAM")
    print("=" * 72)
    print(f"Window ID          : " f"{WINDOW_ID}")
    print(f"Observations       : " f"{len(prices):,}")
    print(f"Requested first day: " f"{START_DATE}")
    print(f"Requested last day : " f"{END_DATE}")
    print(f"Snapshot days      : " f"{len(chunks)}")
    print(f"Load + global sort : " f"{perf_counter() - load_start:.2f} seconds")
    print("=" * 72)

    return {
        "Window_ID": WINDOW_ID,
        "START_DATE": START_DATE,
        "END_DATE": END_DATE,
        "timestamps": timestamps,
        "prices": prices,
        "coins": coins,
        "chunks": chunks,
    }


#################################### REPRODUCIBILITY CHECK #########################################


def VerifyAgainstSearchEngine(
    state,
    prices,
    coins,
    PARAMETERS,
):
    SD, GD, GI, MIN_MC, MAX_MC = PARAMETERS

    (
        search_final_money,
        search_change_count,
        search_phase,
        search_initialized,
    ) = SearchAnalyzeTrades(
        prices,
        coins,
        float(SD),
        float(GD),
        float(GI),
        int(MIN_MC),
        int(MAX_MC),
    )

    validation_final_money = CalculateMarkedPortfolio(state)

    same_money = np.allclose(
        validation_final_money,
        search_final_money,
        rtol=1e-12,
        atol=1e-10,
        equal_nan=True,
    )

    same_trades = np.array_equal(
        state["change_count"],
        search_change_count,
    )

    same_phase = np.array_equal(
        state["phase"],
        search_phase,
    )

    same_initialized = np.array_equal(
        state["initialized"],
        search_initialized,
    )

    passed = same_money and same_trades and same_phase and same_initialized

    initialized = search_initialized

    if np.any(initialized):
        search_profit = float(
            np.mean(
                (search_final_money[initialized] - INITIAL_MONEY)
                / INITIAL_MONEY
                * 100.0
            )
        )
    else:
        search_profit = 0.0

    if not passed:
        raise RuntimeError(
            "Validation does not reproduce the HistoricalAnalysis search engine."
        )

    print()
    print("Parity check: PASS | " f"Search profit: " f"{search_profit:.12f}%")

    return search_profit


#################################### CONTINUOUS VALIDATION #########################################


def AnalyzePreparedWindow(
    PARAMETERS,
    prepared,
    VERIFY_PARITY=False,
    SAVE_COIN_HISTORY=True,
):
    start = perf_counter()

    SD, GD, GI, MIN_MC, MAX_MC = PARAMETERS

    prices = prepared["prices"]

    coins = prepared["coins"]

    chunks = prepared["chunks"]

    WINDOW_ID = prepared["Window_ID"]

    START_DATE = prepared["START_DATE"]

    END_DATE = prepared["END_DATE"]

    #############################
    # INITIALIZE STRATEGY STATE #
    #############################

    state = InitializeTradeState()
    crashing_counter = 0

    daily_summaries = []
    daily_coin_rows = []

    Total = len(chunks)

    ##########################################
    # PROCESS THE ALREADY-LOADED DATA STREAM #
    ##########################################

    for i, (
        chunk_start,
        chunk_end,
        Date,
    ) in enumerate(
        chunks,
        start=1,
    ):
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

        if SAVE_COIN_HISTORY:
            daily_coin_rows.extend(coin_rows)

        elapsed = perf_counter() - start

        speed = i / elapsed if elapsed > 0 else 0.0

        remaining = (Total - i) / speed if speed > 0 else 0.0

        print(
            f"{i:,}/{Total:,} "
            f"({i / Total * 100.0:.2f}%) | "
            f"{Date} | "
            f"Portfolio: "
            f"{summary['Total_Portfolio']:.2f} | "
            f"Profit: "
            f"{summary['Total_Profit_Percent']:.4f}% | "
            f"Open: "
            f"{summary['Open_Position_Count']} | "
            f"Trades: "
            f"{summary['Total_Trade_Count']} | "
            f"ETA: "
            f"{remaining:.1f} sec"
        )

    ############################
    # OPTIONAL PARITY CHECK    #
    ############################

    search_profit = None

    if VERIFY_PARITY:
        search_profit = VerifyAgainstSearchEngine(
            state,
            prices,
            coins,
            PARAMETERS,
        )

    ################
    # SAVE RESULTS #
    ################

    final_summary = daily_summaries[-1]

    maximum_drawdown = CalculateMaximumDrawdown(daily_summaries)

    final_summary["Max_Drawdown_Percent"] = maximum_drawdown

    output_folder = (
        Path("ValidationsResults")
        / WINDOW_ID
        / (
            f"P"
            f"{final_summary['Total_Profit_Percent']:.2f}_"
            f"SD{float(SD):.2f}_"
            f"GD{float(GD):.2f}_"
            f"GI{float(GI):.2f}_"
            f"MINMC{int(MIN_MC)}_"
            f"MAXMC{int(MAX_MC)}"
        )
    )

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_df = pd.DataFrame(daily_summaries)

    summary_path = output_folder / "Summary.parquet"

    summary_df.to_parquet(
        summary_path,
        index=False,
    )

    coins_df = pd.DataFrame(daily_coin_rows)

    if SAVE_COIN_HISTORY:
        coins_path = output_folder / "Coins.parquet"

        coins_df.to_parquet(
            coins_path,
            index=False,
        )

        final_date_string = str(chunks[-1][2])

        final_coins_df = coins_df[coins_df["Date"] == final_date_string].copy()

        final_coins_path = output_folder / "FinalCoins.parquet"

        final_coins_df.to_parquet(
            final_coins_path,
            index=False,
        )

    else:
        coins_path = None
        final_coins_path = None

    print()
    print("=" * 72)
    print("CONTINUOUS VALIDATION FINISHED")
    print("=" * 72)
    print(f"Period: " f"{START_DATE} -> {END_DATE}")
    print(
        "Parameters: "
        f"SD={SD}, "
        f"GD={GD}, "
        f"GI={GI}, "
        f"MIN_MC={MIN_MC}, "
        f"MAX_MC={MAX_MC}"
    )
    print(f"Final return: " f"{final_summary['Total_Profit_Percent']:.4f}%")
    print(f"Maximum daily drawdown: " f"{maximum_drawdown:.4f}%")
    print(f"Open positions: " f"{final_summary['Open_Position_Count']}")
    print(f"Completed trades: " f"{final_summary['Total_Trade_Count']}")

    if search_profit is not None:
        print(f"Parity check: PASS " f"({search_profit:.12f}% search)")

    print(f"Strategy replay time: " f"{perf_counter() - start:.2f} seconds")
    print(f"Daily results: " f"{summary_path}")

    if coins_path is not None:
        print(f"Daily coin states: " f"{coins_path}")
        print(f"Final coin states: " f"{final_coins_path}")

    return (
        summary_df,
        coins_df,
        state,
    )


def AnalyzeWindow(
    PARAMETERS,
    START_DATE,
    END_DATE,
    VERIFY_PARITY=True,
    SAVE_COIN_HISTORY=True,
):
    """
    Backwards-compatible one-strategy wrapper.

    For validating multiple regions, PrepareValidationWindow once and call
    AnalyzePreparedWindow repeatedly instead.
    """

    prepared = PrepareValidationWindow(
        START_DATE,
        END_DATE,
    )

    return AnalyzePreparedWindow(
        PARAMETERS=PARAMETERS,
        prepared=prepared,
        VERIFY_PARITY=VERIFY_PARITY,
        SAVE_COIN_HISTORY=SAVE_COIN_HISTORY,
    )


if __name__ == "__main__":

    ########################################################
    # SELECT THE EXACT REGIONS FILE YOU WANT TO VALIDATE   #
    ########################################################

    REGIONS_FILE = Path("TempFiles/" "Coarse_PromisingRegions5D.parquet")

    START_DATE = "2026-06-21"

    END_DATE = "2026-08-19"

    # Available representatives:
    # - "PEAK"
    # - "BEST"
    # - "CENTER"
    REPRESENTATIVE = "PEAK"

    # The shared-engine parity was already verified during debugging.
    # Keeping it enabled for the first region gives a cheap safety check.
    VERIFY_FIRST_REGION = True

    # Set to False if you only need Summary.parquet and want even less output work.
    SAVE_COIN_HISTORY = True

    table = pq.read_table(REGIONS_FILE)

    database = table.to_pandas()

    prefix = REPRESENTATIVE.upper()

    required_columns = [
        f"{prefix}_SD",
        f"{prefix}_GD",
        f"{prefix}_GI",
        f"{prefix}_MIN_MC",
        f"{prefix}_MAX_MC",
    ]

    missing_columns = [
        column for column in required_columns if column not in database.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing representative columns in "
            f"{REGIONS_FILE}: "
            f"{missing_columns}"
        )

    ########################################################
    # LOAD / SORT THE ~29M OBSERVATIONS ONLY ONCE          #
    ########################################################

    prepared = PrepareValidationWindow(
        START_DATE,
        END_DATE,
    )

    total_start = perf_counter()

    for i in range(len(database)):
        print()
        print("#" * 72)
        print(
            f"VALIDATING REGION "
            f"{database['Region'].iloc[i]} "
            f"USING "
            f"{prefix} PARAMETERS"
        )
        print("#" * 72)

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
            SAVE_COIN_HISTORY=(SAVE_COIN_HISTORY),
        )

    print()
    print("=" * 72)
    print("ALL REGIONS FINISHED")
    print("=" * 72)
    print(f"Regions validated: " f"{len(database):,}")
    print(
        f"Total replay time after one-time load: "
        f"{perf_counter() - total_start:.2f} seconds"
    )
    print("=" * 72)
