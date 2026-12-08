from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR)) if str(ROOT_DIR) not in sys.path else None

from datetime import datetime, timedelta
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

from AnalysisModule.FullAnalysis import MakeDisjointSearchRegions
from AnalysisModule.HistoricalAnalysis import (
    AnalyzeTrades as SearchAnalyzeTrades,
    GenerateMarketCrashValues,
    CalculateMarkedPortfolio,
    SummarizeTradeMetrics,
    GenerateParameterValues,
    InitializeTradeState,
    BuildActiveCoinMask,
    DetectTimestampUnit,
    LoadWindowTrades,
    SLIPPAGE_RATES,
    ProcessTrades,
    INITIAL_MONEY,
    SYMBOLS_ID,
    SIZE,
)

# Map internal coin IDs back to their human-readable symbols
ID_SYMBOLS = {coin_id: symbol for symbol, coin_id in SYMBOLS_ID.items()}


def VerifyAgainstSearchEngine(state, prices, coins, PARAMETERS, active_coins):
    """Compares the validation state against the HistoricalAnalysis search engine to ensure consistency."""
    SD, GD, GI, MIN_MC, MAX_MC = PARAMETERS

    # Run the core search engine simulation to get the baseline results
    search_final_money, search_change_count, search_phase, search_initialized, search_max_dd, search_sharpe = (
        SearchAnalyzeTrades(
            prices, coins, float(SD), float(GD), float(GI), int(MIN_MC), int(MAX_MC), active_coins
        )
    )

    # Calculate the portfolio value from the current validation state
    validation_final_money = CalculateMarkedPortfolio(state)

    # Check if the financial outcomes are effectively identical (accounting for floating point errors)
    same_money = np.allclose(
        validation_final_money,
        search_final_money,
        rtol=1e-12,
        atol=1e-10,
        equal_nan=True,
    )

    # Ensure all tracking arrays (money, trades, phases, initialization) match perfectly
    passed = (
        same_money
        and np.array_equal(state["change_count"], search_change_count)
        and np.array_equal(state["phase"], search_phase)
        and np.array_equal(state["initialized"], search_initialized)
        and np.isclose(state["portfolio_metrics"][2] * 100.0, search_max_dd,
                       rtol=1e-10, atol=1e-10)
        and np.isclose(state["portfolio_metrics"][0],
                       np.sum(validation_final_money[active_coins]),
                       rtol=1e-10, atol=1e-7)
        and np.isclose(_TradeSharpe(state), search_sharpe,
                       rtol=1e-10, atol=1e-10)
    )

    # Raise an error if the validation logic deviates from the search engine
    if not passed:
        raise RuntimeError(
            "Validation does not reproduce the HistoricalAnalysis search engine."
        )

    # Include all active allocations, including uninitialized cash.
    tradable_init = active_coins
    search_profit = (
        float(
            np.mean(
                (search_final_money[tradable_init] - INITIAL_MONEY)
                / INITIAL_MONEY
                * 100.0
            )
        )
        if np.any(tradable_init)
        else 0.0
    )
    return search_profit


def _TradeSharpe(state):
    n, mean_ret, m2 = state["trade_metrics"][:3]
    variance = m2 / (n - 1) if n > 1 else 0.0
    return float(mean_ret / np.sqrt(variance)) if variance > 0 else 0.0


def BuildSnapshot(
    state, Date, SD, GD, GI, MIN_MC, MAX_MC, crashing_counter, active_coins
):
    final_money = CalculateMarkedPortfolio(state)
    initialized = state["initialized"]
    tradable_init = active_coins
    phase = state["phase"]

    active_coin_count = int(np.sum(tradable_init))
    open_position_count = int(np.sum((phase == 2) & tradable_init))
    total_trade_count = int(np.sum(state["change_count"][tradable_init]))

    if active_coin_count > 0:
        total_portfolio = float(np.sum(final_money[tradable_init]))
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

    # The legacy field remains trade-level (not calendar-time Sharpe).
    sharpe = _TradeSharpe(state)
    if not np.isclose(total_portfolio, state["portfolio_metrics"][0],
                      rtol=1e-10, atol=1e-7):
        raise RuntimeError("Tracked equity differs from marked portfolio.")

    # Package the aggregated metrics into a summary dictionary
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
        "Metrics_Version": 8,
        **SummarizeTradeMetrics(state["trade_metrics"]),
    }

    # Generate row data for each active coin for this specific date
    coin_rows = []
    for coin_id in range(SIZE):
        if not tradable_init[coin_id]:
            continue
        coin_rows.append(
            {
                "Date": str(Date),
                "Symbol": ID_SYMBOLS[coin_id],
                "ID": int(coin_id),
                "Final_Portfolio": float(final_money[coin_id]),
                "Open_Position": bool(phase[coin_id] == 2),
                "Last_Price": float(state["last_price"][coin_id]) if initialized[coin_id] else np.nan,
                "Trade_Count": int(state["change_count"][coin_id]),
            }
        )
    return summary, coin_rows


def AnalyzePreparedWindow(
    PARAMETERS,
    prepared,
    VERIFY_PARITY=False,
    SAVE_COIN_HISTORY=True,
    MODULE="AnalysisModule",
    regime="bullish_regime",
):
    """Runs the trade simulation over a prepared time window and saves the performance results."""
    SD, GD, GI, MIN_MC, MAX_MC = PARAMETERS

    # Unpack the pre-loaded data and chunk boundaries
    prices, coins, chunks, WINDOW_ID, START_DATE, END_DATE = (
        prepared["prices"],
        prepared["coins"],
        prepared["chunks"],
        prepared["Window_ID"],
        prepared["START_DATE"],
        prepared["END_DATE"],
    )

    active_coins = BuildActiveCoinMask(regime)
    state = InitializeTradeState()
    crashing_counter = 0
    daily_summaries, daily_coin_rows = [], []

    # Process trades chronologically, chunk by chunk (day by day)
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
            active_coins
        )

        # Build a daily snapshot of our portfolio and coin states
        summary, coin_rows = BuildSnapshot(
            state, Date, SD, GD, GI, MIN_MC, MAX_MC, crashing_counter, active_coins
        )
        daily_summaries.append(summary)
        if SAVE_COIN_HISTORY:
            daily_coin_rows.extend(coin_rows)

    # Optional parity check against the C++/Numba search engine output
    search_profit = (
        VerifyAgainstSearchEngine(state, prices, coins, PARAMETERS, active_coins)
        if VERIFY_PARITY
        else None
    )

    if not daily_summaries:
        raise RuntimeError("No validation data available.")
    final_summary = daily_summaries[-1]
    # BuildSnapshot already contains the cumulative high-frequency drawdown.
    # Do not replace it with a drawdown sampled only at daily closes.

    # Setup the output directory structure based on parameter configuration
    output_folder = (
        Path(f"{MODULE}/ValidationsResults")
        / WINDOW_ID
        / f"P{final_summary['Total_Profit_Percent']:.2f}_SD{float(SD):.2f}_GD{float(GD):.2f}_GI{float(GI):.2f}_MINMC{int(MIN_MC)}_MAXMC{int(MAX_MC)}"
    )
    output_folder.mkdir(parents=True, exist_ok=True)

    # Save summary metrics to a parquet file
    summary_df = pd.DataFrame(daily_summaries)
    summary_df.to_parquet(output_folder / "Summary.parquet", index=False)

    # Conditionally save detailed coin histories and the final state
    coins_df = pd.DataFrame(daily_coin_rows)
    if SAVE_COIN_HISTORY:
        coins_df.to_parquet(output_folder / "Coins.parquet", index=False)
        final_coins_df = coins_df[coins_df["Date"] == str(chunks[-1][2])].copy()
        final_coins_df.to_parquet(output_folder / "FinalCoins.parquet", index=False)

    return summary_df, coins_df, state


def DateToTimestampValue(Date, timestamps):
    """Converts a datetime type object to a int timestamp value"""
    timestamps = np.asarray(timestamps)
    boundary = np.datetime64(str(Date), "ns")

    # If the timestamps are already in datetime format, return the timestamp value
    if np.issubdtype(timestamps.dtype, np.datetime64):
        return boundary

    # If the timestamps are formatted as a number, we detect the units and transform the day to it's adequate timestamp value.
    if np.issubdtype(timestamps.dtype, np.number):
        epoch = np.datetime64("1970-01-01T00:00:00", "ns")
        nanoseconds = int((boundary - epoch) / np.timedelta64(1, "ns"))
        divisor = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}[
            DetectTimestampUnit(timestamps)
        ]
        return nanoseconds / divisor

    # Fallback to string representation
    return str(Date)


def BuildChronologicalChunks(timestamps, START_DATE, END_DATE):
    """Groups timestamps into daily chunks, returning their start and end indices."""
    start_date, end_date = (
        datetime.strptime(START_DATE, "%Y-%m-%d").date(),
        datetime.strptime(END_DATE, "%Y-%m-%d").date(),
    )
    chunks, current_date = [], start_date

    # Iterate day by day, finding the array boundaries using binary search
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

        # Only append a chunk if there is data for this date range
        if end_index > start_index:
            chunks.append((start_index, end_index, np.datetime64(current_date, "D")))
        current_date = next_date
    return chunks


def PrepareValidationWindow(START_DATE, END_DATE, MODULE="AnalysisModule"):
    """Loads historical trade data and prepares chronological chunks for validation."""
    WINDOW_ID = f"S{START_DATE}E{END_DATE}"

    # Load all raw trades within the date range
    timestamps, prices, coins = LoadWindowTrades(
        WINDOW_ID, return_timestamps=True, module=MODULE
    )

    # Pre-calculate chunk bounds for efficient daily processing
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


from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

# Global variable to hold memory-mapped prepared data in worker processes
_WORKER_PREPARED = None


def _init_worker(chunks, start_date, end_date, module):
    """Initializer function that loads arrays via memory-mapping to share RAM across all workers."""
    global _WORKER_PREPARED
    temp_dir = Path(f"{module}/TempFiles")

    # Load arrays with memory mapping ('r') so the OS shares physical RAM across processes
    timestamps = np.load(temp_dir / "timestamps.npy", mmap_mode="r")
    prices = np.load(temp_dir / "prices.npy", mmap_mode="r")
    coins = np.load(temp_dir / "coins.npy", mmap_mode="r")

    _WORKER_PREPARED = {
        "Window_ID": f"S{start_date}E{end_date}",
        "START_DATE": start_date,
        "END_DATE": end_date,
        "timestamps": timestamps,
        "prices": prices,
        "coins": coins,
        "chunks": chunks,  # Use the pre-computed chunks passed from the main process
    }


def _run_single_validation(args):
    i, parameter, save_coin_history, module, regime = args
    sd, gd, gi, min_mc, max_mc = parameter

    try:
        # Pass SAVE_COIN_HISTORY=False during bulk sweeps to prevent I/O bloat
        summary_df, _, _ = AnalyzePreparedWindow(
            PARAMETERS=(sd, gd, gi, min_mc, max_mc),
            prepared=_WORKER_PREPARED,
            VERIFY_PARITY=False,
            SAVE_COIN_HISTORY=False,
            MODULE=module,
            regime=regime,
        )
        return i, True, summary_df.iloc[-1].to_dict()
    except Exception as e:
        return i, False, str(e)


def RunValidationSweep(
    START_DATE,
    END_DATE,
    REGIONS_FILE=Path("AnalysisModule/TempFiles/Fine_PromisingRegions5D.parquet"),
    VERIFY_FIRST_REGION=True,
    MODULE="AnalysisModule",
    SAVE_COIN_HISTORY=True,
    PHASE="Fine",
    MC_STEP=1,
    STEP=0.5,
    regime="bullish_regime",
):
    print(REGIONS_FILE)
    # Load the targeted parameter regions generated by the search algorithm[cite: 1]
    database = pq.read_table(REGIONS_FILE).to_pandas()
    original_regions = [
        {
            "SD_MIN": database["SD_MIN"][i],
            "SD_MAX": database["SD_MAX"][i],
            "GD_MIN": database["GD_MIN"][i],
            "GD_MAX": database["GD_MAX"][i],
            "GI_MIN": database["GI_MIN"][i],
            "GI_MAX": database["GI_MAX"][i],
            "MIN_MC_MIN": database["MIN_MC_MIN"][i],
            "MIN_MC_MAX": database["MIN_MC_MAX"][i],
            "MAX_MC_MIN": database["MAX_MC_MIN"][i],
            "MAX_MC_MAX": database["MAX_MC_MAX"][i],  # Fixed casing here
        }
        for i in range(len(database["Region"]))
    ]
    disjoint_regions = MakeDisjointSearchRegions(original_regions, PHASE)

    PARAMETERS = []
    for region in disjoint_regions:
        sudden_decrease_values = GenerateParameterValues(
            region["SD_MIN"], region["SD_MAX"], STEP
        )
        gradual_decrease_values = GenerateParameterValues(
            region["GD_MIN"], region["GD_MAX"], STEP
        )
        gradual_increase_values = GenerateParameterValues(
            region["GI_MIN"], region["GI_MAX"], STEP
        )
        minimum_market_crash_values = GenerateMarketCrashValues(
            region["MIN_MC_MIN"], region["MIN_MC_MAX"], MC_STEP
        )
        maximum_market_crash_values = GenerateMarketCrashValues(
            region["MAX_MC_MIN"], region["MAX_MC_MAX"], MC_STEP
        )
        for sd in sudden_decrease_values:
            for gd in gradual_decrease_values:
                for gi in gradual_increase_values:
                    for min_mc in minimum_market_crash_values:
                        for max_mc in maximum_market_crash_values:
                            PARAMETERS.append((sd, gd, gi, min_mc, max_mc))

    print(f"GOING TO ITERATE THROUGH: {len(PARAMETERS)}")

    # Prepare the validation data once[cite: 1]
    print("STARTED PREPARING WINDOW DATA")
    prepared = PrepareValidationWindow(START_DATE, END_DATE, MODULE)

    # Save large arrays to disk once so worker processes can memory-map them efficiently
    temp_dir = Path(f"{MODULE}/TempFiles")
    temp_dir.mkdir(parents=True, exist_ok=True)
    np.save(temp_dir / "timestamps.npy", prepared["timestamps"])
    np.save(temp_dir / "prices.npy", prepared["prices"])
    np.save(temp_dir / "coins.npy", prepared["coins"])

    remaining_parameters = PARAMETERS
    start_index_offset = 0

    # Handle the first region sequentially for parity verification if enabled[cite: 1]
    if VERIFY_FIRST_REGION and len(PARAMETERS) > 0:
        print(f"0 / {len(PARAMETERS)} ", end=" ")
        AnalyzePreparedWindow(
            PARAMETERS=PARAMETERS[0],
            prepared=prepared,
            VERIFY_PARITY=True,
            SAVE_COIN_HISTORY=SAVE_COIN_HISTORY,
            MODULE=MODULE,
            regime=regime,
        )
        remaining_parameters = PARAMETERS[1:]
        start_index_offset = 1

    print("Starting parallel validation sweep...")
    tasks = [
        (start_index_offset + idx, param, SAVE_COIN_HISTORY, MODULE, regime)
        for idx, param in enumerate(remaining_parameters)
    ]
    completed_count = start_index_offset
    total_params = len(PARAMETERS)

    # Run the remaining validations concurrently using ProcessPoolExecutor with memory-mapped workers
    with ProcessPoolExecutor(
        initializer=_init_worker,
        max_workers=4,
        initargs=(prepared["chunks"], START_DATE, END_DATE, MODULE),
    ) as executor:
        futures = {
            executor.submit(_run_single_validation, task): task[0] for task in tasks
        }

        for future in as_completed(futures):
            idx, success, err_msg = future.result()
            completed_count += 1
            if not success:
                print(f"\nError in task {idx}: {err_msg}")
            else:
                print(f"{completed_count} / {total_params} completed")


if __name__ == "__main__":
    RunValidationSweep(
        START_DATE="2026-03-04",
        END_DATE="2026-09-06",
        VERIFY_FIRST_REGION=False,
        SAVE_COIN_HISTORY=False,
        STEP=0.05,
        regime="bullish_regime",
    )
