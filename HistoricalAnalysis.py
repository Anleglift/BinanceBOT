from multiprocessing import Pool, shared_memory
from datetime import datetime, timedelta
from time import perf_counter
import pyarrow.parquet as pq
from pathlib import Path
from numba import njit
import pyarrow as pa
import pandas as pd
import numpy as np
import heapq
import os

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

SIZE = len(SYMBOLS_ID)
INITIAL_MONEY = 500.0
TRADING_FEE = 0.00150
MAX_PROCESSES = 8
POOL_CHUNKSIZE = 50

COINS_SHM = None
PRICES_SHM = None

WORKER_COINS_TRADES = None
WORKER_PRICES_TRADES = None


RESULT_COLUMNS = [
    "Window_ID",
    "Phase",
    "Batch_ID",
    "SD",
    "GD",
    "GI",
    "MIN_MC",
    "MAX_MC",
    "Average_Profit",
    "Open_Position_Count",
    "Open_Position_Rate",
    "Total_Trade_Count",
    "Active_Coin_Count",
]


def InitializeWorker(shared_names, shapes, dtypes):
    # Prices trade data
    global WORKER_PRICES_TRADES
    global PRICES_SHM

    PRICES_SHM = shared_memory.SharedMemory(name=shared_names[0])
    WORKER_PRICES_TRADES = np.ndarray(
        shapes[0],
        dtype=dtypes[0],
        buffer=PRICES_SHM.buf,
    )

    # Coins trade data
    global WORKER_COINS_TRADES
    global COINS_SHM

    COINS_SHM = shared_memory.SharedMemory(name=shared_names[1])
    WORKER_COINS_TRADES = np.ndarray(
        shapes[1],
        dtype=dtypes[1],
        buffer=COINS_SHM.buf,
    )


@njit(cache=True)
def ProcessTrades(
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
    shares,
    last_price,
    change_count,
    initialized,
    market_reference,
    market_lowest,
    market_crashing,
    crashing_counter,
):
    """
    Process one already-ordered slice of historical observations.

    This is the ONE trading engine used by both the parameter search and
    continuous validation. The supplied state arrays are modified in place,
    which allows validation to process one chronological chunk at a time
    without resetting the strategy.
    """

    for i in range(len(prices)):

        coin = coins[i]
        price = prices[i]

        last_price[coin] = price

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

            # Track latest/highest reference price
            if price > market_reference[coin]:
                market_reference[coin] = price

            market_change = (
                (price - market_reference[coin]) / market_reference[coin] * 100.0
            )

            # Coin enters market crash
            if market_change <= -SD:
                market_crashing[coin] = True
                market_lowest[coin] = price

                crashing_counter += 1

            market_crash_count = crashing_counter

        else:

            # Track lowest point of crash
            if price < market_lowest[coin]:
                market_lowest[coin] = price

            market_rebound = (price - market_lowest[coin]) / market_lowest[coin] * 100.0

            if market_rebound >= GI:
                # Keep the count from the exact recovery moment, before removing this coin.
                market_crash_count = crashing_counter

                market_crashing[coin] = False
                crashing_counter -= 1

                # Begin a fresh market cycle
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
                change_count[coin] += 1

                reference[coin] = price
                lowest[coin] = price
                highest[coin] = price
                shares[coin] = 0.0

                phase[coin] = 0

    return crashing_counter


def InitializeTradeState():
    """Initialize the complete mutable state used by ProcessTrades."""

    return {
        "phase": np.zeros(SIZE, dtype=np.int8),
        "reference": np.zeros(SIZE, dtype=np.float64),
        "lowest": np.zeros(SIZE, dtype=np.float64),
        "highest": np.zeros(SIZE, dtype=np.float64),
        "money": np.full(SIZE, INITIAL_MONEY, dtype=np.float64),
        "shares": np.zeros(SIZE, dtype=np.float64),
        "last_price": np.zeros(SIZE, dtype=np.float64),
        "change_count": np.zeros(SIZE, dtype=np.int32),
        "initialized": np.zeros(SIZE, dtype=np.bool_),
        "market_reference": np.zeros(SIZE, dtype=np.float64),
        "market_lowest": np.zeros(SIZE, dtype=np.float64),
        "market_crashing": np.zeros(SIZE, dtype=np.bool_),
    }


def CalculateMarkedPortfolio(state):
    """
    Mark open positions at their liquidation value, including the exit fee.
    """

    final_money = state["money"].copy()

    open_positions = (state["phase"] == 2) & state["initialized"]

    final_money[open_positions] = (
        state["shares"][open_positions]
        * state["last_price"][open_positions]
        * (1.0 - TRADING_FEE)
    )

    return final_money


@njit(cache=True)
def _CalculateMarkedPortfolioNumba(
    money,
    shares,
    last_price,
    phase,
    initialized,
):
    final_money = money.copy()

    for coin in range(SIZE):
        if initialized[coin] and phase[coin] == 2:
            final_money[coin] = shares[coin] * last_price[coin] * (1.0 - TRADING_FEE)

    return final_money


@njit(cache=True)
def AnalyzeTrades(prices, coins, SD, GD, GI, MIN_MC, MAX_MC):
    """
    Stateless wrapper used by the multiprocessing parameter search.

    It initializes a fresh state, runs the shared ProcessTrades engine once,
    and returns the same values as the previous implementation.
    """

    phase = np.zeros(SIZE, dtype=np.int8)

    reference = np.zeros(SIZE, dtype=np.float64)
    lowest = np.zeros(SIZE, dtype=np.float64)
    highest = np.zeros(SIZE, dtype=np.float64)

    money = np.full(SIZE, INITIAL_MONEY, dtype=np.float64)
    shares = np.zeros(SIZE, dtype=np.float64)
    last_price = np.zeros(SIZE, dtype=np.float64)

    # changes = np.zeros((SIZE, 10000), dtype=np.float32)
    change_count = np.zeros(SIZE, dtype=np.int32)

    initialized = np.zeros(SIZE, dtype=np.bool_)

    market_reference = np.zeros(SIZE, dtype=np.float64)
    market_lowest = np.zeros(SIZE, dtype=np.float64)
    market_crashing = np.zeros(SIZE, dtype=np.bool_)

    ProcessTrades(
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
        shares,
        last_price,
        change_count,
        initialized,
        market_reference,
        market_lowest,
        market_crashing,
        0,
    )

    final_money = _CalculateMarkedPortfolioNumba(
        money,
        shares,
        last_price,
        phase,
        initialized,
    )

    return final_money, change_count, phase, initialized


# Sudden Decrease, Gradual Decrease and Gradual Increase
def AnalyzeHistoricalTrades(SD, GD, GI, MIN_MC, MAX_MC):
    try:
        final_money, change_count, phase, initialized = AnalyzeTrades(
            WORKER_PRICES_TRADES,
            WORKER_COINS_TRADES,
            SD,
            GD,
            GI,
            MIN_MC,
            MAX_MC,
        )

        active_coin_count = int(np.sum(initialized))
        open_position_count = int(np.sum((phase == 2) & initialized))

        if active_coin_count > 0:
            open_position_rate = open_position_count / active_coin_count * 100.0
            average_profit = float(
                np.mean(
                    (final_money[initialized] - INITIAL_MONEY) / INITIAL_MONEY * 100.0
                )
            )
        else:
            open_position_rate = 0.0
            average_profit = 0.0

        total_trade_count = int(np.sum(change_count[initialized]))

        # Per-coin statistics are intentionally not built for every tested strategy.
        # They were not used by ResultBias and created significant CPU / storage overhead.
        return {
            "SD": float(SD),
            "GD": float(GD),
            "GI": float(GI),
            "MIN_MC": int(MIN_MC),
            "MAX_MC": int(MAX_MC),
            "Average_Profit": average_profit,
            "Open_Position_Count": open_position_count,
            "Open_Position_Rate": float(open_position_rate),
            "Total_Trade_Count": total_trade_count,
            "Active_Coin_Count": active_coin_count,
        }

    except Exception as e:
        raise RuntimeError(
            "There has been an error for analytics of trades with "
            f"Sudden Decrease: {SD:.2f}%, "
            f"Gradual Decrease: {GD:.2f}%, "
            f"Gradual Increase: {GI:.2f}%, "
            f"Minimum Market Crash: {MIN_MC}, "
            f"Maximum Market Crash: {MAX_MC}."
        ) from e


def ParseWindowID(WINDOW_ID):
    if not WINDOW_ID.startswith("S") or "E" not in WINDOW_ID:
        raise ValueError(
            "WINDOW_ID must follow the format "
            "SYYYY-MM-DDEYYYY-MM-DD, for example "
            "S2026-07-21E2026-08-19."
        )

    start_text, end_text = WINDOW_ID[1:].split("E", 1)

    start_date = datetime.strptime(start_text, "%Y-%m-%d").date()
    end_date = datetime.strptime(end_text, "%Y-%m-%d").date()

    if start_date > end_date:
        raise ValueError(
            f"Window start date {start_date} cannot be after end date {end_date}."
        )

    return start_date, end_date


def GetStepDecimals(STEP):
    text = np.format_float_positional(float(STEP), trim="-")

    if "." not in text:
        return 0

    return len(text.split(".", 1)[1])


def GenerateParameterValues(MINIMUM, MAXIMUM, STEP):
    if STEP <= 0:
        raise ValueError("STEP must be greater than zero.")

    if MINIMUM > MAXIMUM:
        raise ValueError(
            f"Minimum parameter value {MINIMUM} cannot be greater than {MAXIMUM}."
        )

    # Anchor every phase to the same zero-based grid.
    # This prevents floating-point drift and differently-offset grids in overlapping regions.
    tolerance = abs(STEP) * 1e-9
    start_grid = int(np.ceil((MINIMUM - tolerance) / STEP))
    end_grid = int(np.floor((MAXIMUM + tolerance) / STEP))

    if start_grid > end_grid:
        return []

    decimals = GetStepDecimals(STEP)

    return [
        round(grid_value * STEP, decimals)
        for grid_value in range(start_grid, end_grid + 1)
    ]


def GenerateMarketCrashValues(MINIMUM, MAXIMUM, MC_DIV):
    if MC_DIV <= 0:
        raise ValueError("MC_DIV must be greater than zero.")

    if MINIMUM > MAXIMUM:
        raise ValueError(
            f"Minimum market-crash value {MINIMUM} cannot be greater than {MAXIMUM}."
        )

    first_value = ((int(MINIMUM) + MC_DIV - 1) // MC_DIV) * MC_DIV

    return list(range(first_value, int(MAXIMUM) + 1, MC_DIV))


def DetectTimestampUnit(values):
    """
    Detect the unit used by numeric Unix timestamps.
    """

    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.number):
        return None

    finite = values[np.isfinite(values)]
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


def NormalizeTimestampSeries(
    timestamps,
):
    """
    Convert a parquet timestamp column into UTC datetime64[ns].

    Handles:
    - datetime columns
    - numeric Unix timestamps
    - numeric Unix timestamps stored as strings
    - normal ISO/date-time strings
    """

    series = pd.Series(
        timestamps,
        copy=False,
    )

    ################################
    # ALREADY A DATETIME TYPE      #
    ################################

    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        converted = pd.to_datetime(
            series,
            utc=True,
            errors="coerce",
        )

    ################################
    # NUMERIC UNIX TIMESTAMP       #
    ################################

    elif pd.api.types.is_numeric_dtype(series.dtype):
        numeric = pd.to_numeric(
            series,
            errors="coerce",
        )

        valid_numeric = numeric.dropna().to_numpy()
        if len(valid_numeric) == 0:
            return pd.Series(
                pd.NaT,
                index=series.index,
                dtype="datetime64[ns]",
            )

        unit = DetectTimestampUnit(valid_numeric)
        converted = pd.to_datetime(
            numeric,
            unit=unit,
            utc=True,
            errors="coerce",
        )

    ################################
    # STRING / OBJECT TIMESTAMP    #
    ################################

    else:
        numeric = pd.to_numeric(
            series,
            errors="coerce",
        )

        numeric_ratio = float(numeric.notna().mean())
        # Numeric Unix timestamps can sometimes be stored as strings.
        if numeric_ratio >= 0.95:
            valid_numeric = numeric.dropna().to_numpy()
            unit = DetectTimestampUnit(valid_numeric)
            converted = pd.to_datetime(
                numeric,
                unit=unit,
                utc=True,
                errors="coerce",
            )
        else:
            converted = pd.to_datetime(
                series,
                utc=True,
                errors="coerce",
            )

    # Convert timezone-aware UTC values into a plain numpy-compatible
    # datetime64[ns] representation. The instant itself remains UTC.
    converted = converted.dt.tz_convert(None)

    return converted


def BuildDayTimestampMask(
    timestamps,
    DAY,
):
    """
    Keep only observations that actually belong to DAY.

    Historical day folders sometimes contain rows from the next calendar day.
    Those rows must not leak into this day's data, otherwise adjacent folders overlap
    and a nominal 30-day window can contain observations from a 31st calendar day.
    """

    values = np.asarray(timestamps)
    day_start = np.datetime64(
        str(DAY),
        "ns",
    )
    day_end = day_start + np.timedelta64(
        1,
        "D",
    )

    if np.issubdtype(
        values.dtype,
        np.datetime64,
    ):
        return (values >= day_start) & (values < day_end)

    if np.issubdtype(
        values.dtype,
        np.number,
    ):
        unit = DetectTimestampUnit(values)
        epoch = np.datetime64(
            "1970-01-01T00:00:00",
            "ns",
        )
        start_ns = int(
            (day_start - epoch)
            / np.timedelta64(
                1,
                "ns",
            )
        )
        end_ns = int(
            (day_end - epoch)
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
        start_value = start_ns / divisor
        end_value = end_ns / divisor
        return (values >= start_value) & (values < end_value)

    converted = pd.to_datetime(
        values,
        utc=True,
        errors="coerce",
    )
    start_timestamp = pd.Timestamp(
        str(DAY),
        tz="UTC",
    )

    end_timestamp = start_timestamp + pd.Timedelta(days=1)
    return np.asarray((converted >= start_timestamp) & (converted < end_timestamp))


def LoadWindowTrades(WINDOW_ID, return_timestamps=False):
    start_date, end_date = ParseWindowID(WINDOW_ID)

    coins_trades = []
    current_date = start_date

    removed_out_of_day_rows = 0
    loaded_rows_before_filter = 0

    while current_date <= end_date:
        day_folder = Path("HistoricalTrades") / str(current_date)

        if not day_folder.exists():
            raise FileNotFoundError(
                f"Historical data folder does not exist: {day_folder}"
            )

        parquet_files = sorted(day_folder.glob("*.parquet"))

        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found in: {day_folder}")

        for file in parquet_files:
            coin_name = file.name.split("_")[0]

            if coin_name not in SYMBOLS_ID:
                continue

            table = pq.read_table(
                file,
                columns=[
                    "timestamp",
                    "price",
                ],
            )

            database = table.to_pandas()

            ################################
            # NORMALIZE TIMESTAMP FORMAT   #
            ################################

            database["timestamp"] = NormalizeTimestampSeries(database["timestamp"])

            database = database.dropna(
                subset=[
                    "timestamp",
                    "price",
                ],
            )

            database = database[np.isfinite(database["price"])].copy()

            database = database[database["price"] > 0.0]

            if len(database) == 0:
                continue

            loaded_rows_before_filter += len(database)

            ##########################################
            # ENFORCE THE NOMINAL DAY OF THE FOLDER #
            ##########################################

            day_mask = BuildDayTimestampMask(
                database["timestamp"].to_numpy(copy=False),
                current_date,
            )

            removed_out_of_day_rows += int(len(database) - np.count_nonzero(day_mask))

            database = database.loc[day_mask].copy()

            if len(database) == 0:
                continue

            database["coin_id"] = SYMBOLS_ID[coin_name]

            coins_trades.append(
                database[
                    [
                        "timestamp",
                        "price",
                        "coin_id",
                    ]
                ]
            )

        current_date += timedelta(days=1)

    if not coins_trades:
        raise RuntimeError(f"No recognized historical trades found for {WINDOW_ID}.")

    coins_trades = pd.concat(
        coins_trades,
        ignore_index=True,
    )

    # Deterministic ordering for equal timestamps.
    coins_trades = coins_trades.sort_values(
        [
            "timestamp",
            "coin_id",
        ],
        kind="mergesort",
    )

    prices = coins_trades["price"].to_numpy(dtype=np.float64)

    coins = coins_trades["coin_id"].to_numpy(dtype=np.int8)

    print(
        f"LOADED ALL COIN DATA | "
        f"Rows: {len(coins_trades):,} | "
        f"Removed outside nominal day folders: "
        f"{removed_out_of_day_rows:,}"
    )

    if return_timestamps:
        timestamps = coins_trades["timestamp"].to_numpy(copy=True)

        return (
            timestamps,
            prices,
            coins,
        )

    return (
        prices,
        coins,
    )


def InitializeData(
    SD_MIN,
    GD_MIN,
    GI_MIN,
    SD_MAX,
    GD_MAX,
    GI_MAX,
    MIN_MC_LOWER,
    MIN_MC_UPPER,
    MAX_MC_LOWER,
    MAX_MC_UPPER,
    STEP,
    MC_DIV,
    WINDOW_ID,
):
    #######################################################
    # INITIALIZE ALL POSSIBLE COMBINATIONS FOR PARAMETERS #
    #######################################################

    sudden_decrease_values = GenerateParameterValues(
        SD_MIN,
        SD_MAX,
        STEP,
    )
    gradual_decrease_values = GenerateParameterValues(
        GD_MIN,
        GD_MAX,
        STEP,
    )
    gradual_increase_values = GenerateParameterValues(
        GI_MIN,
        GI_MAX,
        STEP,
    )

    minimum_market_crash_values = GenerateMarketCrashValues(
        MIN_MC_LOWER,
        MIN_MC_UPPER,
        MC_DIV,
    )
    maximum_market_crash_values = GenerateMarketCrashValues(
        MAX_MC_LOWER,
        MAX_MC_UPPER,
        MC_DIV,
    )

    market_crash_ranges = []
    for MIN_MC in minimum_market_crash_values:
        for MAX_MC in maximum_market_crash_values:
            if MIN_MC <= MAX_MC:
                market_crash_ranges.append(
                    (
                        MIN_MC,
                        MAX_MC,
                    )
                )

    possible_combinations = []
    for sudden_decrease in sudden_decrease_values:
        for gradual_decrease in gradual_decrease_values:
            for gradual_increase in gradual_increase_values:
                for MIN_MC, MAX_MC in market_crash_ranges:
                    possible_combinations.append(
                        (
                            sudden_decrease,
                            gradual_decrease,
                            gradual_increase,
                            MIN_MC,
                            MAX_MC,
                        )
                    )

    if not possible_combinations:
        raise ValueError(
            "No valid parameter combinations were generated for the supplied bounds."
        )

    ##################################################
    # INITIALIZE ALL COIN DATA FOR UPCOMING ANALYSIS #
    ##################################################

    prices, coins = LoadWindowTrades(WINDOW_ID)

    if len(prices) == 0:
        raise RuntimeError(f"No historical prices were loaded for {WINDOW_ID}.")

    print(
        f"TOTAL POSSIBLE COMBINATIONS: {len(possible_combinations):,}\n"
        f"TOTAL TRADES: {len(prices):,}\n"
        f"NEEDED RENDITIONS: {len(possible_combinations) / 25:,.2f}\n"
    )

    return possible_combinations, prices, coins


def WorkerWrapper(args):
    return AnalyzeHistoricalTrades(*args)


def AnalyzeWindow(
    FOLDER,
    STEP,
    MC_DIV,
    TOP_N,
    PARAMETERS,
    PHASE,
    BATCH,
    analysis_root="AnalysisResults",
):
    start = perf_counter()

    output_folder = Path(analysis_root) / FOLDER
    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = output_folder / f"{PHASE}{BATCH}.parquet"

    if output_path.exists():
        print(f"Skipping existing analysis: {output_path}")
        return

    (
        SD_MIN,
        GD_MIN,
        GI_MIN,
        SD_MAX,
        GD_MAX,
        GI_MAX,
        MIN_MC_LOWER,
        MIN_MC_UPPER,
        MAX_MC_LOWER,
        MAX_MC_UPPER,
    ) = PARAMETERS

    possible_combinations, prices, coins = InitializeData(
        SD_MIN,
        GD_MIN,
        GI_MIN,
        SD_MAX,
        GD_MAX,
        GI_MAX,
        MIN_MC_LOWER,
        MIN_MC_UPPER,
        MAX_MC_LOWER,
        MAX_MC_UPPER,
        STEP,
        MC_DIV,
        FOLDER,
    )

    price_shm = None
    coin_shm = None

    try:
        price_shm = shared_memory.SharedMemory(
            create=True,
            size=prices.nbytes,
        )
        coin_shm = shared_memory.SharedMemory(
            create=True,
            size=coins.nbytes,
        )

        # Putting all the trades in shared memory.
        shared_prices = np.ndarray(
            prices.shape,
            dtype=prices.dtype,
            buffer=price_shm.buf,
        )
        shared_coins = np.ndarray(
            coins.shape,
            dtype=coins.dtype,
            buffer=coin_shm.buf,
        )

        shared_prices[:] = prices
        shared_coins[:] = coins

        SHARED_NAMES = [
            price_shm.name,
            coin_shm.name,
        ]
        SHARED_SHAPES = [
            shared_prices.shape,
            shared_coins.shape,
        ]
        SHARED_DTYPES = [
            shared_prices.dtype,
            shared_coins.dtype,
        ]

        CPU_COUNT = os.cpu_count() or 1
        Total = len(possible_combinations)
        PROCESSES = min(
            max(1, CPU_COUNT - 2),
            MAX_PROCESSES,
            Total,
        )

        print(f"Spawned {PROCESSES} processes")

        UPDATE_INTERVAL = max(1, Total // 100)
        POOL_START = perf_counter()

        top_results = []
        tie_breaker = 0

        with Pool(
            processes=PROCESSES,
            initializer=InitializeWorker,
            initargs=(
                SHARED_NAMES,
                SHARED_SHAPES,
                SHARED_DTYPES,
            ),
        ) as pool:
            for i, Result in enumerate(
                pool.imap_unordered(
                    WorkerWrapper,
                    possible_combinations,
                    chunksize=POOL_CHUNKSIZE,
                ),
                start=1,
            ):
                if Result is not None and Result["Average_Profit"] > 0.0:
                    Result["Window_ID"] = FOLDER
                    Result["Phase"] = PHASE
                    Result["Batch_ID"] = int(BATCH)

                    profit = Result["Average_Profit"]
                    tie_breaker += 1

                    item = (
                        profit,
                        tie_breaker,
                        Result,
                    )

                    if len(top_results) < TOP_N:
                        heapq.heappush(
                            top_results,
                            item,
                        )
                    elif profit > top_results[0][0]:
                        heapq.heapreplace(
                            top_results,
                            item,
                        )

                if i % UPDATE_INTERVAL == 0 or i == Total:
                    elapsed = perf_counter() - POOL_START

                    speed = i / elapsed if elapsed > 0 else 0.0
                    remaining = (Total - i) / speed if speed > 0 else 0.0

                    print(
                        f"{i:,}/{Total:,} "
                        f"({i / Total * 100:.2f}%) | "
                        f"{speed:.2f} combinations/sec | "
                        f"ETA: {remaining / 60:.1f} min"
                    )

        results = [result for profit, tie_breaker, result in top_results]
        results.sort(
            key=lambda x: x["Average_Profit"],
            reverse=True,
        )

        if results:
            df = pd.DataFrame(results)
            df = df[RESULT_COLUMNS]
        else:
            df = pd.DataFrame(columns=RESULT_COLUMNS)

        Database_Results = pa.Table.from_pandas(
            df,
            preserve_index=False,
        )
        pq.write_table(
            Database_Results,
            output_path,
            compression="zstd",
        )

        end = perf_counter()
        print(f"Saved {len(df):,} winning strategies to: {output_path}")
        print(f"Finished Analysis in: {end - start:.2f} seconds")

    finally:
        if price_shm is not None:
            price_shm.close()
            price_shm.unlink()

        if coin_shm is not None:
            coin_shm.close()
            coin_shm.unlink()
